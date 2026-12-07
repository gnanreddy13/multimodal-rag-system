# file records in Postgres + MinIO: status, dedupe, requeue, delete
import hashlib
import json
import re

import psycopg
from confluent_kafka import Producer

from common import BUCKET, DB, DEFAULT_COLLECTION, KAFKA, TOPIC, s3_client

STUCK_MINUTES = 5  # queued/processing longer than this can be retried

_producer = None


def connect():
    return psycopg.connect(DB)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


COLLECTION_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,39}")


def collection_name(name):
    """Normalized collection name ('My Notes' -> 'my-notes'), or ValueError if nothing usable is left."""
    name = re.sub(r"[^a-z0-9_-]+", "-", (name or "").strip().lower()).strip("-_")
    if not COLLECTION_NAME.fullmatch(name):
        raise ValueError("collection names use letters, digits, - and _ (up to 40 characters)")
    return name


def list_collections(conn):
    """[(name, number of files)], always including the default collection."""
    rows = dict(conn.execute(
        "SELECT collection, count(*) FROM files WHERE status IS NOT NULL GROUP BY collection"
    ).fetchall())
    rows.setdefault(DEFAULT_COLLECTION, 0)
    return sorted(rows.items(), key=lambda r: (r[0] != DEFAULT_COLLECTION, r[0]))


def get_file(conn, file_id):
    row = conn.execute(
        "SELECT file_id, bucket, key, filename, status, error, collection FROM files WHERE file_id = %s",
        (file_id,),
    ).fetchone()
    if row is None:
        return None
    return dict(zip(["file_id", "bucket", "key", "filename", "status", "error", "collection"], row))


def find_by_hash(conn, content_hash, collection=DEFAULT_COLLECTION):
    row = conn.execute(
        "SELECT file_id, filename, status FROM files WHERE content_hash = %s AND collection = %s",
        (content_hash, collection),
    ).fetchone()
    return dict(zip(["file_id", "filename", "status"], row)) if row else None


def set_status(conn, file_id, status, error=None):
    conn.execute(
        "UPDATE files SET status = %s, error = %s, updated_at = now() WHERE file_id = %s",
        (status, error, file_id),
    )


def list_files(conn, collection=DEFAULT_COLLECTION):
    rows = conn.execute(
        "SELECT f.file_id, COALESCE(f.filename, f.key), f.content_type, f.status, f.error, "
        "(SELECT count(*) FROM chunks c WHERE c.file_id = f.file_id), "
        "f.status IN ('queued', 'processing') AND f.updated_at < now() - make_interval(mins => %s) "
        "FROM files f WHERE f.status IS NOT NULL AND f.collection = %s ORDER BY f.created_at",
        (STUCK_MINUTES, collection),
    ).fetchall()
    keys = ["file_id", "filename", "kind", "status", "error", "chunks", "stuck"]
    return [dict(zip(keys, r)) for r in rows]


def publish(file_id, bucket, key, filename):
    """Send the event to Kafka. Returns None on success, or an error message."""
    global _producer
    if _producer is None:
        _producer = Producer({"bootstrap.servers": KAFKA})
    errors = []
    event = {"file_id": file_id, "bucket": bucket, "key": key, "filename": filename}
    _producer.produce(
        topic=TOPIC,
        key=file_id,
        value=json.dumps(event).encode("utf-8"),
        on_delivery=lambda err, msg: errors.append(err) if err else None,
    )
    left = _producer.flush(10)
    if errors or left:
        return f"could not reach Kafka: {errors[0] if errors else 'timeout'}"
    return None


def requeue(file_id):
    """Put a failed or stuck file back on the queue."""
    with connect() as conn:
        f = get_file(conn, file_id)
        if f is None:
            return "file not found"
        set_status(conn, file_id, "queued")
        conn.commit()
        err = publish(f["file_id"], f["bucket"], f["key"], f["filename"])
        if err:
            set_status(conn, file_id, "failed", err)
            conn.commit()
        return err


def delete_file(file_id):
    """Remove chunks, the files row and the MinIO object."""
    with connect() as conn:
        f = get_file(conn, file_id)
        if f is None:
            return
        conn.execute("DELETE FROM chunks WHERE file_id = %s", (file_id,))
        conn.execute("DELETE FROM files WHERE file_id = %s", (file_id,))
        conn.commit()
    # after the DB commit: if this fails, cleanup.py removes the leftover object
    s3_client().delete_object(Bucket=f["bucket"], Key=f["key"])
