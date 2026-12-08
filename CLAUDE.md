# Multimodal RAG system (semester project, supervisor: Dr. T V Gopal)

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
- UI: Streamlit, minimal design: theme in .streamlit/config.toml (zinc greys + indigo #4f46e5, system font,
  toolbarMode minimal), extra CSS in app.py injected with st.markdown(unsafe_allow_html) (st.html's sanitizer
  drops a <style> with a data: URI). CSS hooks = st-key-<key> classes of keyed containers (msg-user-*,
  msg-assistant-*, sources-*, thumbs-*, file-*, suggestions). Centered layout, welcome screen with suggestion
  cards (default collection), source chips with popovers, "+N not cited", meta line (hover = timing breakdown).

## Done
- Full flow works end to end and was tested in the browser: upload in the UI -> MinIO -> Kafka -> worker -> pgvector -> Gemini answer with citations.
- setup_db.py: pgvector extension, `files` (+ `filename`), `chunks` (+ `chunk_index`).
- common.py: shared config/clients, MiniLM embed (loads from local cache first), word-window chunking (150 words, 30 overlap), Gemini call with retry, image captioning.
- worker.py: text -> chunks -> embed; image -> Gemini caption -> embed. Skips files that already have chunks. Postgres commit before Kafka commit.
- upload.py: `python upload.py <paths...>`, sends the original filename in the event.
- query.py: top-5 from pgvector -> Gemini answer with numbered citations (file + chunk).
- app.py: Streamlit chat UI.
- samples/: 2 Wikipedia texts, 3 Commons images (licenses in samples/SOURCES.md), all ingested.
- Reliability (group 1): `files.status` queued -> processing -> done / failed (+ `error`), set by upload.py and worker.py.
  Failed or stuck (5+ min) files can be retried; sha256 `content_hash` (unique) dedupes uploads, re-uploading failed content retries it.
  Worker replaces chunks + marks done in one transaction, and drops the result if the file was deleted meanwhile.
  store.py: get/list/set_status/requeue/delete_file (chunks + row + MinIO object). cleanup.py: dry run by default, `--apply`
  removes old unprocessed rows, orphan chunks, orphan MinIO objects, and backfills hashes.
  UI sidebar: live status (refreshes every 2s while files are pending), error + Retry, trash icon -> confirm delete.

- Easy to run (group 2): `docker compose up --build` runs everything (kafka, postgres, minio, setup, worker, app on :8501).
  One image (Dockerfile: CPU-only torch, MiniLM baked in) for setup/worker/app; `.dockerignore` keeps .env out of the image.
  Config: all settings in common.py read from env/.env with local-dev defaults; template is `env.example`
  (not `.env.example`: the project deny rule blocks `.env.*`). Compose passes .env via env_file and sets in-network hosts.
  setup_db.py waits for services, then creates tables, bucket and topic. Worker handles SIGTERM (clean consumer-group
  leave) and uses session.timeout.ms=10000. Old experiments moved to scripts/ (run as `python -m scripts.<name>`).
  README.md: architecture, Docker + local quick start, config, layout, troubleshooting.
- Local dev mode still works: `docker compose up -d kafka postgres minio`, then run worker.py / streamlit locally
  (stop the Docker worker/app first: same port 8501 and same Kafka consumer group).

- Measurement (group 3): tests/test_units.py (18 unittest tests, no services; pytest can't be installed from the
  sandbox, so stdlib unittest). tests/integration_test.py (5 end-to-end tests, needs services + a worker, no Gemini,
  cleans up). eval/questions.json (20 answerable: 15 text + 5 image, 3 off-topic) + eval/run_eval.py (hit@1/3/5,
  MRR, best-match distance, latency; saves eval/results/<ts>.json, no Gemini). Baseline: hit@1 95%, hit@5 100%,
  MRR 0.97; answerable worst dist 0.70 vs off-topic closest 0.85. Timer in common.py; worker stores files.timings
  (JSONB) and logs stages; query.answer returns (text, sources, timings), shown under each answer in the UI.
- Compose: restart: unless-stopped on all long-running services; Kafka data on volume `kafkadata`
  (KAFKA_LOG_DIRS=/var/lib/kafka/data), so the topic and queued uploads survive a recreate.
- The user stops the Docker stack when not working on it: start what you need, then `docker compose stop` again.

- File types (group 4): detect.py returns text/pdf/docx/image/unknown from magic bytes; plain text also needs a
  .txt/.md/.markdown/.rst/.text extension (JSON/CSV/code rejected with a message naming the extension).
  extract.py: PDF per page via pypdf (chunks never span pages; chunks.page column), docx via stdlib zipfile+XML
  (no python-docx). Images: PNG/JPEG/WebP sent as-is, GIF first frame converted to PNG with Pillow (Gemini has no
  GIF). Caption prompt adds a "Text in image:" line. files.content_type = text/pdf/docx/image; chunks.kind stays
  text/image. Citations and UI show "page N, chunk M". pypdf==7.1.1 was installed into .venv from a curl-downloaded,
  sha256-verified wheel (pip can't reach PyPI from the sandbox); Docker installs it normally.
  New samples: solar_system.pdf (51 pages), taj_mahal.docx, newtons_cradle.gif, mount_everest.webp, las_vegas_sign.jpg.
  Tests: 34 unit, 8 integration. Eval: 34 answerable, hit@1 97%, MRR 0.98; PDF right page in top 5: 100%
  (best chunk on right page 60%: the PDF's reference/"See also" pages are noise).

- Retrieval (group 5): query.py search(mode) hybrid by default (SEARCH_MODE): pgvector top 20 (HNSW index) +
  Postgres full-text top 20 (generated `chunks.tsv`, GIN index; keyword hits need >= 2 question keywords, else
  "show"/"picture" bury image captions), merged with RRF (k=60). Relevance check: best dist <= RELEVANCE_CUTOFF
  (0.75) or a chunk with all keywords, else NOT_FOUND with no Gemini call. CHUNKING=sentences (default; whole
  sentences up to 150 words, 1+ sentence overlap up to 30 words, long sentences cut into windows; `words` = old).
  extract.strip_end_matter drops "See also"/"References"/... after the first third of the words (PDF 213 -> 105
  chunks). reindex.py requeues text/pdf/docx files (no Gemini). run_eval.py --mode vector|hybrid + relevance
  metrics and cutoff sweep. Eval (hybrid, sentences): hit@1 100% (34/34), MRR 1.00, PDF best chunk on right page
  80%; cutoff 0.75 refuses 7/10 off-topic, 0/34 answerable (distances overlap: answerable worst ~0.72, off-topic
  closest 0.67). Tests: 47 unit, 10 integration. CLIP not done (complicated; only if asked).

- Answers (group 6): query.prepare(question, history) -> (prompt, sources, timer, fixed_answer); answer() returns
  (text, sources, timings, problems). Follow-ups: previous user question as `context` in search(): questions with
  a referring word (it/its/they/them/...) search "context + question" only, others search alone + with context,
  fused with RRF in Python (fuse(), chunk ids). Prompt has the last 3 Q/A pairs (old [n] stripped, answers cut
  to 600 chars). Streaming: common.gemini_stream (retries only before the first piece); app.stream_answer shows
  text with a cursor, timings add "first words". check_citations: drops [n] > len(sources), flags no citations
  (unless "don't know") and cited sources sharing no 5-letter word prefix with their sentence; UI shows cited
  sources first, others in a "not cited" expander. eval/followups.json (12 follow-ups + 4 topic switches):
  follow-up hit@1 67% alone -> 100% with context, switches stay 100%. Tests: 59 unit, 11 integration.

- Safety (group 7): detect.check_file(data, filename) -> (kind, error) used by upload.py (rejects before storing,
  returns (None, error)) and again by the worker: empty, > MAX_UPLOAD_MB (20), unknown type, image > 40 MP
  (Pillow header only) or damaged, docx unzipped > 50 MB; extract: PDF > MAX_PDF_PAGES (300); worker: > 3000
  chunks. Streamlit maxUploadSize 20. Prompt injection: query.SYSTEM goes in Gemini system_instruction (common
  gemini/gemini_stream `system=`), sources in <source> tags with tag text escaped (_tag_safe), INJECTION regex
  flags sources (s["suspicious"], injection_warnings in problems). eval/injection_check.py (3 Gemini calls,
  --old, --case): old prompt 2/3 (leaked its instructions), new 3/3. Collections: files.collection +
  chunks.collection (copy, indexed), unique (collection, content_hash); store.collection_name normalizes
  ('My Notes' -> 'my-notes'), list_collections; search/retrieve/prepare/answer take collection=; SQL filters
  c.collection and sets hnsw.iterative_scan = strict_order (pgvector 0.8.7). UI: collection selectbox + "+"
  popover, switching clears the chat. CLI: upload.py/query.py --collection. No auth (collections are not users).
  Tests: 73 unit, 13 integration.

- Public benchmark: eval/run_beir.py (ingest / score / delete) with BEIR SciFact in eval/data/scifact/ (downloaded
  with the user's OK, 2.8 MB zip, CC BY-NC, eval/data/ is git-ignored). Abstracts ingested through the real pipeline
  into collection beir-scifact (5,183 files, 10,674 chunks, 113 s). Doc rank = best chunk, 50 chunks fetched.
  Results: vector nDCG@10 0.641 (MTEB reports ~0.64 for MiniLM), hybrid 0.695; hybrid latency 63 ms mean after
  counting keyword matches with per-term tsquery (was 104 ms with tsvector_to_array). Sidebar lists max 30 files
  with a filter box for big collections. The beir-scifact collection was deleted on 2026-12-07 (re-create: run_beir.py ingest).

- Image benchmark: eval/run_coco.py (download / ingest / score / delete), first 200 images of the COCO Karpathy
  test split (eval/data/coco/test.parquet from HF yerevann/coco-karpathy + images from images.cocodataset.org, http
  only; downloaded with the user's OK). Collection coco-200: 199/200 captioned (coco_85329.jpg always empty from
  Gemini -> excluded; caption_image now raises "Gemini returned no caption"), ~200 Gemini calls used once, 24 min.
  1,000 descriptions as queries; vector recall@1 79.6/76.0/65.6% at 50/100/200 images, recall@10 97.1% at 200.
  Hybrid was worse for images (61.1% with equal RRF weights). Now KEYWORD_WEIGHT = 0.5 in query.py (weighted RRF):
  COCO 63.5%, SciFact nDCG@10 0.700, own eval + follow-ups still 100%. Keyword search only for text chunks was
  tried and rejected (own eval 94%, follow-ups 83%: images lose in mixed collections). Collections beir-scifact
  and coco-200 were deleted on 2026-12-07 (re-create with the scripts' ingest; COCO costs ~200 Gemini calls).
- Decided 2026-12-07: project left as is, no per-user login and no CLIP.
- OCR for scanned PDFs (2026-12-07): extract.from_pdf(data, ocr=, pause=) finds pages with < OCR_MIN_WORDS (5)
  words and an image, copies them into PDFs of up to OCR_PAGES_PER_CALL (5) pages (pypdf PdfWriter, single pages
  if > 15 MB) and sends each to Gemini as application/pdf (common.ocr_pdf, OCR_SYSTEM in system_instruction,
  '=== PAGE k ===' markers split by split_by_markers). Typed pages never go to Gemini. Settings OCR=on|off,
  MAX_OCR_PAGES=50 (fails the file above that). Worker records an "ocr" timing (files.timings ? 'ocr' marks
  OCR'd files); reindex.py skips them unless --ocr. No new dependencies. Sample samples/bicycle_history_scan.pdf
  (2 image-only pages, made by scripts/make_scanned_sample.py): OCR exact, 1 call, 5.4 s. Eval: 38 answerable
  (+4 scanned-pdf), hit@1 100%. Tests: 89 unit (fake OCR), 13 integration (no Gemini).
- Pictures inside PDFs/Word (2026-12-07): extract.pdf_page_images (own XObject walk incl. forms, size read before
  decoding, decode via pypdf.generic._image_xobject._xobj_to_image) and docx_images (rels + a:blip r:embed order);
  worth_describing: min side 100, area >= 40k px, <= 40 MP; dedupe by sha256; MAX_DOC_IMAGES=20 per file;
  common.describe_images = IMAGES_PER_CALL (5) images per Gemini call, '=== IMAGE k ===' markers, DOC_IMAGES_SYSTEM.
  Chunks "Figure on page N: ..." / "Figure k in the document: ..." (chunks.kind text; the word "Image" was tried
  and made keyword search match "which image shows" questions to document figures). Scanned pages go to OCR,
  not description. DOC_IMAGES=on|off. timings "images". reindex.py downloads each PDF/docx and counts Gemini
  work (extract.gemini_work) and skips those files unless --gemini (--ocr = old name); solar_system.pdf has 20+
  pictures and is NOT re-processed (4 calls) - its figures aren't described. Samples library_report.pdf (bar
  chart) + print_shop_process.docx (diagram), made by scripts/make_figure_samples.py (fixtures make_pdf/make_docx
  now embed images; a bakery sample was dropped: it broke the "sourdough" off-topic tests). Eval: 42 answerable
  (+4 doc-image), hit@1 100%, off-topic refused 7/10. Tests: 104 unit, 13 integration.
- ViDoRe DocVQA benchmark (2026-12-07): eval/run_vidore.py (prepare / ingest / ingest-captions / score / delete),
  data in eval/data/vidore-docvqa/ (HF vidore/docvqa_test_subsampled_beir, MIT, 292 MB, downloaded with the user's OK).
  500 scanned pages packed 5 per image-only PDF -> 100 PDFs, collection vidore-docvqa (Gemini OCR); page rank = best
  chunk of 100 fetched. 99/100 PDFs ingested (10 failed on 2026-12-07 on Gemini 503 / the 500/day limit, retried
  2026-12-08; docvqa_098.pdf still fails: OCR found no text). 18 of 495 ingested pages have no text.
  Hybrid: 446 questions on ingested pages nDCG@5 0.307, recall@5 0.357, MRR@10 0.296, hit@1 0.249 (all 451: nDCG@5
  0.304, recall@5 0.353, MRR@10 0.293, hit@1 0.246); 21 ms search. Low because DocVQA questions are vague ("What is
  the purchase order number?"). Captions vs OCR (first 50 pages, 46 questions, collection vidore-docvqa-captions,
  47/50 captioned, 3 empty Gemini replies): OCR nDCG@5 0.501 / recall@5 0.565 / MRR@10 0.484 / hit@1 0.435,
  captions 0.529 / 0.609 / 0.511 / 0.457. Fix found: Gemini sometimes drops === PAGE k === markers ->
  common.MissingMarkers, extract.from_pdf re-OCRs that batch page by page. Collections vidore-docvqa and
  vidore-docvqa-captions still exist. Tests: 106 unit.
- WebQA mixed benchmark (2026-12-08): eval/run_webqa.py (download / prepare / ingest / score / delete), M-BEIR
  version on HF (mteb/mbeir_webqa_task1 text, task2 images+titles; WebQA is CC0), downloaded with the user's OK:
  ~315 MB in eval/data/webqa/ (image file read with HTTP range requests: only 131 of 4,032 blocks of 1.7 MB).
  Collection webqa (kept): 100 text questions (answers + 5,000 random snippets) + 100 image questions (162 answer
  images + 38 others, each a docx with title + picture; user chose "with titles"), 5,401 files, 200 Gemini calls,
  0 failed, 45 min. Hybrid: text hit@1 0.92 / recall@5 0.915, image hit@1 0.91 / recall@5 0.93; vector text 0.90,
  image 0.86. Titles only (figure chunks ignored): image hit@1 0.86. Top hit is an image: 0% of text questions,
  95% of image questions. Random distractors (M-BEIR dropped WebQA's hard negatives). Tests: 107 unit.
- Code simplified (2026-12-08), same output: eval/bench.py holds what the 4 benchmark scripts shared (status_counts,
  filenames, ingest(items) + wait, files_in, delete_collection, ndcg/scores/summarize, modes, save);
  extract.ocr_pages (OCR + marker fallback, out of from_pdf) and extract.pdf_figures (one "worth describing" filter
  for pdf_page_images and gemini_work); common._with_retries shared by gemini() and gemini_stream();
  split_ocr_pages renamed split_by_markers. Checked: own eval (hybrid + vector), ViDoRe and WebQA scores identical
  to before, 13 integration tests, real OCR + streamed answer (2 Gemini calls). Tests: 110 unit.
- Fixes from the demo rehearsal (2026-12-08): (1) an off-topic question asked after another question passed the
  relevance check on the previous question's chunks (follow-up search "context + question") and cost a Gemini call.
  query.search now returns "closest" + keyword_match from the FIRST search only (the question itself, or
  "context + question" when it refers back), among its top k; is_relevant uses "closest". Off-topic after an earlier
  question let through: 89/110 -> 33/110 (= the 3/10 that pass alone); all 16 follow-ups/switches still relevant;
  own eval, follow-up eval and WebQA identical. Integration test 14 added. (2) app.py reads st.chat_input before the
  sidebar, so "New chat" shows from the first question. Tests: 110 unit, 14 integration.

## Possible improvements (not started; recommended order)
1. (done, see above)
2. (done, see above)
3. (done, see above)
4. (done, see above)
5. (done, see above; CLIP image embeddings left out)
6. (done, see above)
7. (done, see above; real per-user accounts/login not done)

## How to work with me (Gnan)
- Goal: turn the demo into a reliable working project: no errors, easy to run, measurable.
- Do NOT ask me learning questions, quiz me, ask for my predictions, or explain concepts. Learning happens in a separate chat.
- Normal communication is fine: short status updates, and questions only when you need a real decision or are blocked (missing file, key problem).
- Run the code yourself, read the errors, fix them and re-run until it works.
- Test the whole flow end to end before saying you're done, and tell me how to run it.
- Black-box the models (Gemini, MiniLM). Keep the free-tier call volume low.
- Never read or print .env. The key is GEMINI_API_KEY, loaded with load_dotenv().
- Never run git commit, git push or git add, and never add Co-Authored-By lines. I make all commits myself.
- Don't commit passwords or keys. The hardcoded DB/MinIO passwords are local-dev only.