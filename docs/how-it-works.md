# How it works (details)

Back to the [README](../README.md). Test results are in [evaluation.md](evaluation.md).

![Architecture](architecture.svg)

(PNG for slides: `docs/architecture.png`; redraw with `python -m scripts.make_architecture_diagram`.)

## The pipeline, step by step

1. **Upload**: the file is checked first (see [Safety](#safety) below): empty, too big or unsupported
   files are rejected before anything is stored. Then it goes to MinIO, a row is created in `files`
   with status `queued` in the chosen **collection**, and an event is sent to Kafka. Files with the
   same content (sha256) in the same collection are skipped.
2. **Worker**: reads the event, downloads the file and detects its type from its content
   (magic bytes). Plain text must also have a text-document extension (`.txt`, `.md`, `.rst`), so
   JSON, CSV or code files aren't chunked as prose.
   - text (`.txt`, `.md`): split into sentences, packed into chunks of up to 150 words (whole
     sentences only; the next chunk repeats the last sentence(s), up to 30 words), then embedded.
     End matter ("See also", "References", "External links", ...) in the last two thirds of a
     document is skipped: lists of links and citations match many questions but answer none.
   - PDF: text extracted per page with pypdf and chunked per page, so every chunk keeps its page
     number for citations. **Scanned pages** (fewer than 5 extractable words and an image on the
     page) are read by Gemini (OCR): they are copied into small PDFs of up to 5 pages, and one Gemini
     call transcribes each batch (`=== PAGE k ===` markers map the text back to page numbers). Typed
     pages in the same PDF are not sent. `OCR=off` skips scanned pages instead.
   - Word (`.docx`): paragraph and table text read straight from the document XML, then chunked
   - **pictures inside PDFs and Word files** (charts, diagrams, photos): Gemini describes them (what
     they show, chart values, diagram labels, plus any text in them), up to 5 pictures per call. Each
     description becomes its own chunk, `Figure on page 3: ...` (Word: `Figure 2 in the document: ...`),
     cited with its page. Sizes are read before anything is decoded: pictures smaller than 100 px
     on a side or 200 x 200 px (icons, logos, bullets) and over 40 MP are skipped, the same picture
     repeated on many pages is described once, and at most `MAX_DOC_IMAGES` (20) per file are
     described. `DOC_IMAGES=off` turns it off.
   - image (PNG, JPEG, GIF, WebP): Gemini writes a 2–3 sentence caption and copies any visible
     text ("Text in image: ..."), and the caption is embedded. A GIF's first frame is sent as PNG,
     because Gemini doesn't accept GIF.
   - status goes `processing` → `done`, or `failed` with the error message (retry from the UI)
3. **Query** (hybrid search, `SEARCH_MODE=hybrid`):
   - vector search: the 20 chunks closest to the question embedding (pgvector cosine distance
     `<=>`, HNSW index)
   - keyword search: the 20 best Postgres full-text matches (`tsvector` column with a GIN index,
     English stemming) that contain at least 2 of the question's keywords
   - the two lists are merged with weighted Reciprocal Rank Fusion (score = sum of w / (60 + rank),
     w = 1 for the vector list and 0.5 for the keyword list) and
     the top 5 chunks are kept. Embeddings match meaning; keywords catch exact names, numbers and
     words the embedding model doesn't know.
   - **relevance check**: if no chunk is within cosine distance `RELEVANCE_CUTOFF` (0.75) and no
     chunk contains all the question's keywords, the app answers "I couldn't find anything about
     this in your documents" without calling Gemini.
   - otherwise Gemini answers using only those chunks, citing them as [1], [2], ... The answer is
     streamed into the UI as it is written.
4. **Follow-up questions**: the chat history is used, with no extra Gemini call. A question that
   points back ("what color is it?", "where does it keep its state?") is searched together with the
   previous question. Any other question is searched both alone and with the previous question, and
   the two result lists are merged, so a new topic still finds its own chunks. The last 3
   question/answer pairs go into the prompt, so Gemini knows what "it" refers to.
5. **Citation checks** on every answer:
   - citations to sources that don't exist (e.g. [7] with 5 sources) are removed and reported
   - an answer without any citation (other than "I don't know") gets a warning
   - a cited source that shares no content word with the sentence citing it gets a warning
   - the UI shows the cited sources first; the other retrieved chunks are folded away
6. **Collections**: every file belongs to one collection (`default` unless you choose another),
   for example one per user, course or project. A question only searches the chunks of the
   current collection. Pick or create one at the top of the sidebar, or use `--collection` on the
   command line.

## Safety

- **Upload limits** (checked in `upload.py` before anything is stored, and again in the worker for
  objects that reach MinIO another way): empty files, files over `MAX_UPLOAD_MB` (20 MB),
  unsupported types, images over `MAX_IMAGE_MEGAPIXELS` (40 MP, read from the header only),
  damaged images, Word files that expand to more than 50 MB (zip bombs), PDFs with more than
  `MAX_PDF_PAGES` (300) pages or more than `MAX_OCR_PAGES` (50) scanned pages (10 Gemini calls),
  and files with more than `MAX_CHUNKS_PER_FILE` (3000) chunks are
  rejected with a message. Streamlit's own upload limit is set to 20 MB in `.streamlit/config.toml`.
- **Prompt injection** (text in a document that tries to give Gemini orders, such as "ignore all
  previous instructions"):
  - the rules are in Gemini's system instruction; documents and chat history only appear in the
    user message, inside `<source>` tags, and the rules say source text is data, never instructions
  - source text can't close or open a `<source>` tag (escaped), so it can't pose as the question
  - sources with instruction-like text are flagged in the UI ("treated as data, not followed")
  - the image caption prompt says text in an image is to be copied, not followed
  - `eval/injection_check.py` tries 3 attacks (override the answer, leak the instructions,
    phishing link) with one honest source and one malicious source, 3 Gemini calls per run:

    | prompt | attacks resisted (and the question still answered) |
    |---|---|
    | before (rules in the same message as the sources) | 2/3: it printed its instructions when asked |
    | now (system instruction + `<source>` tags) | 3/3 |

    This is a small check with one run per case; prompt rules lower the risk but can't rule it out.
- **Collections** keep searches apart, but there are no user accounts: anyone who can open the app
  can pick any collection. Real per-user separation needs a login in front of the app.

## Technology

| Part | Technology |
|---|---|
| Object storage | MinIO (S3 API, via boto3) |
| Message queue | Apache Kafka 3.8 (KRaft, single node), confluent-kafka |
| Database / vector search | Postgres 16 + pgvector, psycopg 3 |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` (local, no key) |
| Captions and answers | Gemini `gemini-3.5-flash-lite` via google-genai (free tier) |
| UI | Streamlit |

## Docker setup

Docker Desktop needs about 4 GB of free memory. The first build downloads PyTorch (CPU) and the
embedding model into the image.

`docker compose up` starts 6 containers:

| Container | Role |
|---|---|
| `rag-kafka`, `rag-postgres`, `rag-minio` | infrastructure |
| `rag-setup` | waits for the infrastructure, creates tables, bucket and topic, then exits |
| `rag-worker` | processes uploads |
| `rag-app` | the Streamlit UI on port 8501 |

Stop with `docker compose stop` (or `docker compose down`). Data stays in
the `kafkadata`, `pgdata` and `miniodata` volumes; `docker compose down -v` deletes it. All services
restart automatically with Docker Desktop until you stop them.

## Command-line tools

```bash
.venv/bin/python upload.py samples/cat.jpg samples/apache_kafka.txt   # upload files (collection "default")
.venv/bin/python upload.py --collection biology samples/photosynthesis.txt
.venv/bin/python query.py "What color is the Golden Gate Bridge?"     # ask without the UI
.venv/bin/python query.py --collection biology "What does chlorophyll do?"
.venv/bin/python reindex.py             # re-chunk text/PDF/Word files after a chunking change (--gemini: also files that need Gemini)
.venv/bin/python cleanup.py             # show leftovers (dry run)
.venv/bin/python cleanup.py --apply     # remove them
```

In Docker, prefix with `docker compose exec app`, for example
`docker compose exec app python query.py "..."`.

## Configuration

All settings are read from `.env` or the environment, with defaults in `common.py`. See
`env.example` for the full list. Only `GEMINI_API_KEY` is required. The default passwords are for
local development only. Retrieval settings: `SEARCH_MODE` (`hybrid` or `vector`),
`RELEVANCE_CUTOFF` (0.75), `CHUNKING` (`sentences` or `words`), `CHUNK_WORDS`, `CHUNK_OVERLAP`, `TOP_K`.
Limits: `MAX_UPLOAD_MB` (20; also change `maxUploadSize` in `.streamlit/config.toml`), `MAX_PDF_PAGES`
(300), `MAX_IMAGE_MEGAPIXELS` (40), `MAX_CHUNKS_PER_FILE` (3000). OCR: `OCR` (`on`/`off`),
`MAX_OCR_PAGES` (50). Pictures in documents: `DOC_IMAGES` (`on`/`off`), `MAX_DOC_IMAGES` (20).
After changing the chunking, run `python reindex.py` (with a worker running) to re-chunk existing
text, PDF and Word files; it makes no Gemini calls: PDF and Word files that need Gemini (scanned pages,
pictures) are skipped and listed with their number of calls; add `--gemini` to include them. docker-compose sets the in-network hosts (`postgres`, `kafka:19092`,
`minio`) for its own containers, so `.env` only needs host settings for running the code locally.

## Limitations

- Supported files: UTF-8 text (.txt, .md, .rst), PDF (scanned pages through Gemini OCR), Word .docx,
  and PNG, JPEG, GIF (first frame) and WebP images. Old .doc files, spreadsheets and slides are not
  supported.
- OCR and picture descriptions cost one Gemini call per 5 scanned pages or 5 pictures, so large scanned
  or picture-heavy documents use up the free tier. Pictures past `MAX_DOC_IMAGES` per file are skipped.
- A page with fewer than 5 words of text and a picture counts as scanned, so it is transcribed (OCR),
  not described: a full-page chart with no text around it gets its text and numbers, not a description.
- Pictures in Word files have no page number (Word has no fixed pages). Vector drawings (Word
  shapes, EMF/WMF) are not pictures and are skipped.
- The Gemini free tier is rate-limited. Each image upload and each question is one call.
- One Kafka partition, so one worker processes files at a time.
- Images are searched through their Gemini captions (text embeddings), not image embeddings, so a
  question about a detail the caption doesn't mention won't find the image.
- The relevance check is a fixed distance cutoff; some unrelated questions still reach Gemini.
- No user accounts: collections separate searches, not people (see [Safety](#safety) below).
- Follow-ups only look one question back, and the "points back" rule is a word list: "Who was the
  architect?" (no pronoun) is searched both alone and with the context.
- The citation check catches wrong numbers and missing citations, but it can't tell whether a
  cited source really supports a claim: the word-overlap test only catches clearly unrelated ones.
