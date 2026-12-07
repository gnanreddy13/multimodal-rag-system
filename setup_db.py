# One-time setup, safe to run again: waits for Postgres, MinIO and Kafka,
# then creates/migrates the tables, the MinIO bucket and the Kafka topic.
import sys
import time

import psycopg
from confluent_kafka.admin import AdminClient, NewTopic

from common import BUCKET, DB, KAFKA, TOPIC, s3_client


def wait_for(name, check, timeout=90):
    start = time.time()
    while True:
        try:
            check()
            print(f"{name}: ok")
            return
        except Exception as e:
            if time.time() - start > timeout:
                print(f"{name}: not reachable after {timeout}s ({e})")
                sys.exit(1)
            time.sleep(2)


def check_kafka():
    # log_level 0: no connection-refused spam while Kafka is still starting
    AdminClient({"bootstrap.servers": KAFKA, "log_level": 0}).list_topics(timeout=5)


wait_for("postgres", lambda: psycopg.connect(DB).close())
wait_for("minio", lambda: s3_client().list_buckets())
wait_for("kafka", check_kafka)

conn = psycopg.connect(DB)
cur = conn.cursor()

cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
cur.execute("""
    CREATE TABLE IF NOT EXISTS files (
        file_id TEXT PRIMARY KEY,
        bucket TEXT NOT NULL,
        key TEXT NOT NULL,
        content_type TEXT NOT NULL
    )
""")
cur.execute("ALTER TABLE files ADD COLUMN IF NOT EXISTS filename TEXT")
cur.execute("""
    CREATE TABLE IF NOT EXISTS chunks (
        id SERIAL PRIMARY KEY,
        file_id TEXT NOT NULL,
        kind TEXT NOT NULL,          -- 'text' or 'image'
        content TEXT NOT NULL,       -- the text chunk, or the image caption
        embedding vector(384) NOT NULL
    )
""")
cur.execute("ALTER TABLE chunks ADD COLUMN IF NOT EXISTS chunk_index INT NOT NULL DEFAULT 0")
cur.execute("CREATE INDEX IF NOT EXISTS chunks_file_id_idx ON chunks (file_id)")
cur.execute("ALTER TABLE chunks ADD COLUMN IF NOT EXISTS page INT")  # PDF page number, NULL otherwise
# keyword search: words of each chunk, stemmed by Postgres ('english'), kept up to date automatically
cur.execute(
    "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS tsv tsvector "
    "GENERATED ALWAYS AS (to_tsvector('english', content)) STORED"
)
cur.execute("CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv)")
# approximate nearest-neighbour index for vector search (HNSW graph), so search stays fast with many chunks
cur.execute("CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops)")

# processing status, error message and content hash (dedupe) for every file
cur.execute("ALTER TABLE files ADD COLUMN IF NOT EXISTS status TEXT")  # queued / processing / done / failed
cur.execute("ALTER TABLE files ADD COLUMN IF NOT EXISTS error TEXT")
cur.execute("ALTER TABLE files ADD COLUMN IF NOT EXISTS content_hash TEXT")
cur.execute("ALTER TABLE files ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT now()")
cur.execute("ALTER TABLE files ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT now()")
# collections: separate sets of files (e.g. one per user or project). Search only looks inside one.
# chunks.collection is a copy of files.collection, so search can filter chunks without a join.
cur.execute("ALTER TABLE files ADD COLUMN IF NOT EXISTS collection TEXT NOT NULL DEFAULT 'default'")
cur.execute("ALTER TABLE chunks ADD COLUMN IF NOT EXISTS collection TEXT NOT NULL DEFAULT 'default'")
cur.execute("CREATE INDEX IF NOT EXISTS chunks_collection_idx ON chunks (collection)")
# the same file may be in two collections, but only once per collection
cur.execute("DROP INDEX IF EXISTS files_content_hash_key")
cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS files_collection_hash_key ON files (collection, content_hash)")
cur.execute(
    "UPDATE chunks c SET collection = f.collection FROM files f "
    "WHERE f.file_id = c.file_id AND c.collection <> f.collection"
)
# per-stage processing times in ms, e.g. {"download": 12, "caption": 1450, "embed": 30, "store": 8, "total": 1500}
cur.execute("ALTER TABLE files ADD COLUMN IF NOT EXISTS timings JSONB")
# files ingested before the status column existed
cur.execute(
    "UPDATE files f SET status = 'done' WHERE status IS NULL "
    "AND EXISTS (SELECT 1 FROM chunks c WHERE c.file_id = f.file_id)"
)
conn.commit()
conn.close()
print("files + chunks tables ready")

s3 = s3_client()
try:
    s3.create_bucket(Bucket=BUCKET)
    print(f"bucket '{BUCKET}' created")
except (s3.exceptions.BucketAlreadyOwnedByYou, s3.exceptions.BucketAlreadyExists):
    print(f"bucket '{BUCKET}' ready")

admin = AdminClient({"bootstrap.servers": KAFKA})
if TOPIC in admin.list_topics(timeout=10).topics:
    print(f"topic '{TOPIC}' ready")
else:
    admin.create_topics([NewTopic(TOPIC, num_partitions=1, replication_factor=1)])[TOPIC].result()
    print(f"topic '{TOPIC}' created")
