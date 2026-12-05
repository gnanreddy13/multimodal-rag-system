import psycopg

conn = psycopg.connect("host=localhost port=5432 dbname=rag user=rag password=rag")
cur = conn.cursor()

cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
cur.execute("""
    CREATE TABLE IF NOT EXISTS chunks (
        id SERIAL PRIMARY KEY,
        file_id TEXT NOT NULL,
        kind TEXT NOT NULL,          -- 'text' or 'image'
        content TEXT NOT NULL,       -- the text chunk, or the image caption
        embedding vector(384) NOT NULL
    )
""")
conn.commit()
print("chunks table ready")
conn.close()
