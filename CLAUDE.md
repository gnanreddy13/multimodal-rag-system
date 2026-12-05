# Multimodal RAG system (semester project, supervisor: Dr. T V Gopal)

## Deadline
Working live demo in ~2 days (by Dec 7, 2026). Prefer simple and working over clever. Cut scope before adding risk.

## Architecture
Upload -> MinIO (S3, bucket `uploads`) -> Kafka topic `file-upload` -> worker
 -> detect_type (magic bytes)
 -> text: chunk -> embed
 -> image: caption with Gemini -> embed caption
 -> Postgres + pgvector (`chunks` table, vector(384), cosine `<=>`)
Query: embed question -> top-k from pgvector -> Gemini writes answer with citations (file + chunk).

## Stack
- Python venv in .venv, `confluent-kafka`, `psycopg[binary]` (psycopg3, %s placeholders), `boto3`
- docker-compose: apache/kafka:3.8.0 (rag-kafka), pgvector/pgvector:pg16 (rag-postgres), Chainguard MinIO (rag-minio)
- Embeddings: local sentence-transformers `all-MiniLM-L6-v2` (384 dims), no key needed
- LLM: Gemini via `google-genai`, model `gemini-3.5-flash-lite` (free tier, keep call volume low, pause between calls)
- UI: Streamlit (minimal)

## Done
upload.py -> MinIO -> Kafka -> consumer_test.py (worker) -> `files` table, idempotent insert
(file_id PRIMARY KEY, ON CONFLICT DO NOTHING), manual Kafka commit after Postgres commit,
NoSuchKey handled as a poison message. Gemini key and text+image calls verified (gemini_test.py).

## Left to do
1. setup_db.py (pgvector extension + `chunks` table), embed_test.py
2. Worker: text branch (chunk + embed), image branch (caption + embed caption)
3. Query script, then Streamlit page with upload + ask box + cited sources
4. samples/ (2 text files, 3 different images), demo rehearsal

## How to work with me (Gnan)
- I need to defend this project to my professor, so I must understand every line.
- Explain each change in 2-3 plain lines. After each step, ask me ONE short question about it
  before moving on, and wait for my answer. If I say "skip quiz", skip it.
- Small pieces, one step at a time. Black-box the models (Gemini, MiniLM); do not explain internals.
- Never read or print .env. The key is GEMINI_API_KEY, loaded with load_dotenv().
- Do not commit passwords or keys. Existing hardcoded DB/MinIO passwords are for local dev only.
- Before the deadline, run a "demo defense" quiz with professor-style questions.
- Never run git commit, git push or git add, and never add Co-Authored-By lines. I make all commits myself.