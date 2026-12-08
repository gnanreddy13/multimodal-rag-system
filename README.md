# Multimodal RAG system

Upload your documents and pictures, then ask questions about them in a chat. The app finds the
parts that contain the answer and Gemini writes a short answer that says exactly where it came
from (file, page and chunk).

Works with: text files (`.txt`, `.md`, `.rst`), PDFs (including scanned pages), Word (`.docx`)
and images (PNG, JPEG, GIF, WebP).

Semester project, supervisor: Dr. T V Gopal.

![Architecture](docs/architecture.svg)

## How it works, in 5 steps

1. **You upload a file.** It is checked (size, type), stored, and put in a queue.
2. **A background worker reads it.** Text is split into small pieces ("chunks"). Scanned pages
   are read by Gemini (OCR), and pictures are described by Gemini, so they become text too.
3. **Each chunk is turned into numbers** (an embedding) that capture its meaning, and saved in
   a database that can search by meaning.
4. **You ask a question.** The app finds the 5 best chunks, by meaning and by keywords. If
   nothing matches, it says so without calling Gemini.
5. **Gemini writes the answer** from those 5 chunks only, with numbered citations like [1], [2].
   The sources are shown under the answer.

More detail (every step, safety, all settings): [docs/how-it-works.md](docs/how-it-works.md).

## Run it (Docker)

You need Docker Desktop and a free Gemini API key from https://aistudio.google.com/apikey.

```bash
cp env.example .env
```

Open `.env` and put your key after `GEMINI_API_KEY=`. Then:

```bash
docker compose up --build
```

Open http://localhost:8501. The first build takes a few minutes; later starts take seconds.

To try it with the sample files (6 images, so 6 Gemini calls), upload them in the UI or run:

```bash
docker compose exec app python upload.py samples/apache_kafka.txt samples/photosynthesis.txt samples/solar_system.pdf samples/taj_mahal.docx samples/cat.jpg samples/golden_gate_bridge.jpg samples/red_apple.jpg samples/newtons_cradle.gif samples/mount_everest.webp samples/las_vegas_sign.jpg
```

Then ask, for example, "What color is the Golden Gate Bridge?".

Stop with:

```bash
docker compose stop
```

Your data is kept. `docker compose down -v` deletes it.

## Using the app

- **Sidebar:** upload files, see their status (queued → processing → done or failed), retry or
  delete them.
- **Collections:** separate groups of files (for example one per course). A question only
  searches the current collection. Pick or create one at the top of the sidebar.
- **Chat:** ask questions and follow-ups ("what color is it?"). Click a source to see the text
  the answer used.

Command line (in Docker, start each with `docker compose exec app python` instead of `.venv/bin/python`):

```bash
.venv/bin/python upload.py samples/cat.jpg                   # upload files
.venv/bin/python query.py "What color is the Golden Gate Bridge?"   # ask a question
.venv/bin/python cleanup.py                                  # show leftovers (add --apply to remove them)
.venv/bin/python reindex.py                                  # re-chunk files after changing chunk settings
```

Add `--collection <name>` to `upload.py` or `query.py` to use another collection.

## Run the Python code without Docker (development)

Keep only the databases and queue in Docker, so code changes apply right away:

```bash
docker compose up -d kafka postgres minio
```

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/python setup_db.py
```

Create `.env` first (see above). Then run the worker and the UI in two terminals:

```bash
.venv/bin/python worker.py
```

```bash
.venv/bin/streamlit run app.py
```

Don't run these and the Docker `worker`/`app` containers at the same time (same port 8501, same
Kafka consumer group).

## Does it work? (tests and results)

```bash
.venv/bin/python -m unittest discover -s tests -v   # 110 unit tests, nothing needs to be running
```

```bash
.venv/bin/python tests/integration_test.py          # 14 end-to-end tests, needs the services + a worker
```

```bash
.venv/bin/python eval/run_eval.py                   # search quality on our own 52 questions
```

None of these call Gemini. Main results:

| Test set | What it checks | Result |
|---|---|---|
| Own questions (42 answerable, 10 off-topic) | right file found first | 100% (42/42); 7 of 10 off-topic refused |
| Own follow-up questions (12) | "it", "they" understood | 100% (75% without the chat history) |
| BEIR SciFact (5,183 science abstracts, 300 claims) | text search | nDCG@10 0.700 (vector only: 0.641) |
| MS-COCO (200 photos, 1,000 descriptions) | finding photos | right photo in top 10: 97.1% |
| ViDoRe DocVQA (500 scanned pages, 451 questions) | scanned documents | nDCG@5 0.30 (vague questions) |
| WebQA (5,401 files, text and images mixed) | text and images together | top hit right: text 92%, images 91% |

All numbers, commands and explanations: [docs/evaluation.md](docs/evaluation.md).

## Built with

| Part | Technology |
|---|---|
| File storage | MinIO |
| Queue | Apache Kafka |
| Database and search | Postgres + pgvector |
| Embeddings | `all-MiniLM-L6-v2` (runs locally, no key) |
| OCR, captions and answers | Gemini `gemini-3.5-flash-lite` (free tier) |
| UI | Streamlit |

## Settings

All settings live in `.env` (template: `env.example`). Only `GEMINI_API_KEY` is required.
Useful ones: `SEARCH_MODE` (`hybrid` or `vector`), `MAX_UPLOAD_MB` (20), `OCR` and `DOC_IMAGES`
(`on`/`off`). The full list is in [docs/how-it-works.md](docs/how-it-works.md#configuration).

## Files in this repo

| File | What it does |
|---|---|
| `app.py` | the chat UI (Streamlit) |
| `upload.py` | uploads a file and queues it |
| `worker.py` | processes queued files: read, describe, chunk, embed, store |
| `query.py` | searches and asks Gemini for a cited answer |
| `extract.py`, `detect.py` | read text from PDF/Word, detect the file type |
| `common.py` | settings, embeddings, chunking, Gemini calls |
| `store.py`, `cleanup.py`, `reindex.py`, `setup_db.py` | file records, cleanup, re-processing, database setup |
| `tests/` | unit and end-to-end tests |
| `eval/` | question sets and benchmark scripts |
| `samples/` | sample files (licenses in `samples/SOURCES.md`) |
| `docs/` | architecture diagram and detailed docs |
| `scripts/` | early experiments and generators for samples and the diagram |

## Limitations

- No user accounts: anyone who opens the app can see every collection.
- Old `.doc`, spreadsheets and slides are not supported.
- Gemini's free tier is rate-limited: each image, each 5 scanned pages and each question is a call.
- Images are found through Gemini's description of them, so details it didn't mention can't be found.

Full list: [docs/how-it-works.md](docs/how-it-works.md#limitations).

## Troubleshooting

| Problem | Fix |
|---|---|
| `env file .env not found` | `cp env.example .env` and add your key |
| a file stays `queued` | the worker isn't running: `docker compose logs worker` |
| a file shows `failed` | the error is shown under it; click **Retry** (Gemini limits usually pass after a minute) |
| my files are gone from the list | check the collection selected at the top of the sidebar |
| upload says the file is too big | raise `MAX_UPLOAD_MB` in `.env` and `maxUploadSize` in `.streamlit/config.toml` |
| port 8501 or 9092 already in use | stop the local `streamlit` / other Kafka, or change the port in `docker-compose.yml` |
