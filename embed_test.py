import psycopg
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")  # first run downloads ~90MB

conn = psycopg.connect("host=localhost port=5432 dbname=rag user=rag password=rag")
cur = conn.cursor()

sentences = [
    "A golden retriever playing in the park",
    "Kafka stores events in topics and partitions",
    "A red sports car parked on a street",
]
for s in sentences:
    vec = model.encode(s).tolist()
    cur.execute(
        "INSERT INTO chunks (file_id, kind, content, embedding) VALUES (%s,%s,%s,%s::vector)",
        ("toy", "text", s, str(vec)),
    )
conn.commit()

query = "dog outside"
qvec = model.encode(query).tolist()
cur.execute(
    "SELECT content, embedding <=> %s::vector AS dist FROM chunks "
    "WHERE file_id = 'toy' ORDER BY dist LIMIT 3",
    (str(qvec),),
)
for row in cur.fetchall():
    print(round(row[1], 3), row[0])
conn.close()
