# Tests and evaluation (details)

Back to the [README](../README.md). How the system works is in [how-it-works.md](how-it-works.md).

Run these from the project root with the venv. Unit tests need nothing running. The integration
test and the evaluation need the infrastructure and a worker (the Docker stack or a local
`worker.py`). None of them call Gemini.

```bash
.venv/bin/python -m unittest discover -s tests -v   # 110 unit tests: chunking, end matter, type detection, upload limits, PDF/docx extraction, OCR and document pictures (fake Gemini), Gemini retries, hashing, citation checks, follow-ups, collections, prompt injection
.venv/bin/python tests/integration_test.py          # 14 end-to-end tests: text/PDF/docx -> worker -> search, dedupe, rejected uploads, failures, retry, delete, keyword search, no-Gemini refusal (also after another question), follow-up, collections
.venv/bin/python eval/run_eval.py                   # retrieval quality on eval/questions.json (hybrid)
.venv/bin/python eval/run_eval.py --mode vector     # same with vector search only, for comparison
```

## Own questions

`eval/questions.json` has 42 answerable questions about the sample files
(15 text, 5 PDF, 4 scanned PDF, 4 Word, 8 image, 2 about text inside images, 4 answered only by a chart
or diagram inside a PDF or Word file), each with the file that contains the
answer (and the page, for PDF), plus 10 off-topic questions. Many
are worded differently from the source on purpose (for example "a picture of a pet" for the cat
photo). For each question the script finds the rank of the first chunk from the right file and reports:

- **hit@k**: share of questions where the right file is in the top k. The app sends the top 5
  chunks to Gemini, so hit@5 means the answer was available to it.
- **MRR** (mean reciprocal rank): the average of 1/rank, which rewards ranking the right file higher.
- **PDF page accuracy**: whether the best chunk from the right file is on the right page, and
  whether a chunk from the right page is in the top 5 sent to Gemini
- **best-match distance** for answerable vs off-topic questions
- **relevance check**: share of off-topic questions refused without Gemini, share of answerable
  questions wrongly refused, and the same for a sweep of other cutoffs
- average embedding and search latency

Each run is saved to `eval/results/<timestamp>.json` with the settings used, so runs with different
settings can be compared. Results with the 11 files in the index (`eval/results/20261207-*.json`):

| | vector, word windows (before) | vector, sentences | **hybrid, sentences (current)** |
|---|---|---|---|
| hit@1 | 97% (33/34) | 97% (33/34) | **100% (34/34)** |
| hit@3 / hit@5 | 100% | 100% | 100% |
| MRR | 0.98 | 0.98 | **1.00** |
| PDF: best chunk on the right page | 60% (3/5) | 80% (4/5) | 80% (4/5) |
| PDF: right page in the top 5 | 100% | 100% | 100% |
| chunks in the index (PDF) | 213 | 105 | 105 |
| latency (embed + search) | ~15 ms | ~15 ms | ~17 ms |

This table is from when the set had 34 answerable questions. With the scanned PDF and the chart/diagram
samples added it has 42, and the current setup still gets all 42 at rank 1 (hit@1 100%) and refuses
7 of the 10 off-topic questions.

- **Sentence chunking + skipping end matter** removed the PDF's 30 pages of references (213 → 105
  chunks); those were what won the PDF page misses before.
- **Hybrid search** fixed the one text miss: "What coordination service was removed in version
  4.0?" matched a chunk of the user's `benchmark.txt` by meaning; the keyword search finds the
  Kafka chunk with "removed", "4.0" and "ZooKeeper". Keyword hits must contain at least 2 of the
  question's keywords: with any single word, words like "show" and "picture" pulled text chunks
  above the image captions (image hit@1 dropped to 38%).
- **Relevance cutoff**: with 0.75, 7 of 10 off-topic questions are answered "not found" without a
  Gemini call and no answerable question is refused. The distances overlap (answerable worst ~0.72,
  off-topic closest 0.67), so a lower cutoff would start refusing real questions; the other 3
  off-topic questions still go to Gemini, which answers that the sources don't contain it.
- 34 questions is a small set, and the keyword rule was chosen on it, so treat these numbers as a
  sanity check rather than a benchmark.

## Follow-up questions

`eval/followups.json` has 12 follow-up questions that only make sense
after an earlier one ("What color is it painted?" after "Is there a picture of the Golden Gate
Bridge?") and 4 topic switches ("What does chlorophyll do?" after a Kafka question). `run_eval.py`
searches each one without and with the previous question:

| | question alone | with the previous question |
|---|---|---|
| follow-ups: hit@1 / hit@5 | 75% / 75% | **100% / 100%** |
| topic switches: hit@1 / hit@5 | 100% / 100% | 100% / 100% |

Using only "previous + current question" for every question also gets follow-ups to 100%, but then
topic switches drop to 25% hit@1. That's why only questions with a word that points back ("it",
"its", "they", "them", ...) are searched with the context alone.

## Public benchmark: BEIR SciFact (text)

The questions above were written for the sample files, and
some settings were chosen on them. As an independent check, `eval/run_beir.py` uses
[BEIR](https://github.com/beir-cellar/beir) SciFact: 5,183 scientific abstracts and 300 test claims
with labelled relevant abstracts (CC BY-NC, so the data isn't in the repo; the download command is at
the top of the script). Every abstract goes through the normal pipeline (upload → MinIO → Kafka →
worker) into its own collection `beir-scifact`; no Gemini calls are needed.

```bash
.venv/bin/python eval/run_beir.py ingest   # once: 5,183 files, ~2 minutes with one worker
.venv/bin/python eval/run_beir.py          # vector vs hybrid, saved to eval/results/beir-<timestamp>.json
.venv/bin/python eval/run_beir.py delete   # remove the collection again
```

| 300 claims, 5,183 abstracts (10,674 chunks) | vector | **hybrid** |
|---|---|---|
| nDCG@10 | 0.641 | **0.700** |
| recall@10 | 0.809 | **0.833** |
| MRR@10 | 0.589 | **0.661** |
| hit@1 (top abstract is relevant) | 47% | **57%** |
| search latency (embed + search), mean / p95 | 19 / 22 ms | 62 / 111 ms |

- Hybrid search improves nDCG@10 by 0.059 (+9%) on data it was not tuned on (0.695 with equal
  weights for both lists, 0.700 with the keyword list at half weight, see the image benchmark).
- The vector-only score is in line with what is published for all-MiniLM-L6-v2 on SciFact (about
  0.64 on the MTEB leaderboard), so chunking and search work as expected. For comparison, the
  BEIR paper reports about 0.67 for BM25 keyword search alone.
- Ingestion: 5,183 files in 113 s with one worker (about 46 files per second).
- The keyword part made hybrid search slow at this size (104 ms mean). Counting matched keywords
  with one tsquery match per keyword instead of unpacking each chunk's word list halved it, with
  identical results.
- A document's rank is the rank of its best chunk (50 chunks are fetched and the first 10 distinct
  abstracts kept). Scores are not directly comparable to systems that embed whole documents.

## Image benchmark: MS-COCO

The image questions above are only 10. `eval/run_coco.py` uses 200
images from the standard COCO test split (Karpathy split), each with 5 descriptions written by people,
as 1,000 search queries: does "A man with a red helmet on a small moped on a dirt road" find its photo?
The images go through the normal pipeline into collection `coco-200`, so Gemini captions each one
(about 200 calls, once; re-running the benchmark makes none). Descriptions are CC BY 4.0, images are
under their Flickr licenses, so neither is in the repo; download steps are at the top of the script.

```bash
.venv/bin/python eval/run_coco.py download   # 200 images, ~34 MB
.venv/bin/python eval/run_coco.py ingest     # ~200 Gemini captions, ~25 minutes with rate-limit pauses
.venv/bin/python eval/run_coco.py            # vector vs hybrid, saved to eval/results/coco-<timestamp>.json
.venv/bin/python eval/run_coco.py delete     # remove the collection again
```

| vector search | 50 images | 100 images | 200 images |
|---|---|---|---|
| recall@1 | 79.6% | 76.0% | 65.6% |
| recall@5 | 96.8% | 97.0% | 92.3% |
| recall@10 | 100% | 99.2% | 97.1% |
| MRR | 0.87 | 0.85 | 0.77 |

| 200 images | vector | hybrid, equal weights (before) | **hybrid, keyword weight 0.5 (now)** |
|---|---|---|---|
| recall@1 | 65.6% | 61.1% | 63.5% |
| recall@5 | 92.3% | 89.4% | 90.3% |
| MRR | 0.77 | 0.74 | 0.75 |

- Two out of three descriptions find their exact photo at rank 1, and 97% within the top 10. Search
  takes ~17 ms.
- Bigger collections are harder (more look-alike photos: COCO has many "a man riding a skateboard"
  scenes). recall@1 drops from 80% to 66% between 50 and 200 images, while recall@10 stays above
  97%. Results on the full 5,000-image test set would be lower; papers report both sizes for this reason.
- **Hybrid search was worse for images** (-4.5 points recall@1 with equal weights), unlike text.
  COCO descriptions share common words ("a man", "a table") with many captions, so the keyword list
  adds look-alikes. Variants compared on all three evals (no Gemini calls):

  | variant | COCO recall@1 | SciFact nDCG@10 | own eval hit@1 | follow-ups hit@1 |
  |---|---|---|---|---|
  | equal weights (before) | 61.1% | 0.695 | 100% | 100% |
  | keyword search only for text chunks | 65.6% | 0.695 | 94% | 83% |
  | **keyword list at half weight (chosen)** | **63.5%** | **0.700** | **100%** | **100%** |
  | keyword list at 0.3 weight | 64.2% | 0.698 | 100% | 100% |
  | stricter keyword matching (40% / 50% of words) | 62.2–62.5% | 0.678–0.683 | 97–100% | 100% |

  Text-only keyword search fixes photo-only collections but hurts mixed ones: text chunks can then
  score in both lists and images in only one, so images lose. Half weight is better than before on
  every eval. A photo-only collection still does slightly better with `SEARCH_MODE=vector`.
- Ingestion: 199 of 200 images captioned in 24 minutes; Gemini's rate limit was hit 9 times and the
  retries succeeded. One image (a 3D-rendered portrait) is always returned empty by Gemini, most likely
  its safety filter; it's left out of the scores and the worker now reports it as "Gemini returned no
  caption" instead of crashing.
- COCO descriptions read much like Gemini's captions, which favours the caption approach. CLIP
  (embedding the image itself, no Gemini calls) could be compared on the same benchmark.

## Scanned-document benchmark: ViDoRe DocVQA

`eval/run_vidore.py` uses the DocVQA part of
[ViDoRe](https://huggingface.co/vidore) (`vidore/docvqa_test_subsampled_beir`, MIT): 500 scanned
page images (forms, letters, reports from industry archives) and 451 questions, each with its
answer page. `prepare` packs the pages 5 at a time into 100 image-only PDFs, `ingest` sends them
through the normal pipeline (Gemini OCR, 1 call per PDF) into collection `vidore-docvqa`, and the
score is the rank of the right page (a page's rank = its best chunk). No Gemini calls when scoring.

```bash
.venv/bin/python -I eval/run_vidore.py prepare          # after downloading corpus/queries/qrels into eval/data/vidore-docvqa/
.venv/bin/python -I eval/run_vidore.py ingest           # ~100 Gemini OCR calls; run again to retry failed files
.venv/bin/python -I eval/run_vidore.py ingest-captions  # optional: first 50 pages as images (~50 caption calls)
.venv/bin/python -I eval/run_vidore.py                  # score, saved to eval/results/vidore-<timestamp>.json
.venv/bin/python -I eval/run_vidore.py delete           # remove the collections again
```

Results (hybrid search, 2026-12-08; 99 of 100 PDFs ingested, 1 failed: OCR found no text on any of its 5 pages):

| questions | nDCG@5 | recall@5 | MRR@10 | hit@1 |
|---|---|---|---|---|
| 446 whose page was ingested (495 pages) | 0.307 | 0.357 | 0.296 | 0.249 |
| all 451 (missing pages count as misses) | 0.304 | 0.353 | 0.293 | 0.246 |

OCR vs image captions on the first 50 pages (46 questions; `ingest-captions` sends each page as an
image and stores Gemini's caption, collection `vidore-docvqa-captions`):

| first 50 pages | nDCG@5 | recall@5 | MRR@10 | hit@1 |
|---|---|---|---|---|
| OCR | 0.501 | 0.565 | 0.484 | 0.435 |
| image captions | 0.529 | 0.609 | 0.511 | 0.457 |

- Search latency 21 ms. OCR took about 20 s per 5-page call.
- The scores are low because many DocVQA questions don't say which document they mean: "What is
  the purchase order number?" or "What is the telephone number mentioned at the beginning?" fit
  dozens of the 500 forms. Text-based retrievers score low on this subset in the ViDoRe paper too;
  models that embed the page image (ColPali) do better.
- Captions do slightly better than OCR on the same 50 pages, but the difference is small
  (46 questions). 3 of the 50 images got no caption (Gemini returned an empty reply); their
  questions count as misses.
- 18 of the 495 ingested pages gave no text (mostly photos or near-empty pages).
- Gemini problems seen during ingestion: "high demand" (503) errors, the free tier's 500 requests
  per day (10 PDFs failed on 2026-12-07 and were retried the next day), and a few multi-page replies
  without the `=== PAGE k ===` markers. The worker now OCRs those pages one at a time instead of
  failing the file.

## Mixed text + image benchmark: WebQA

`eval/run_webqa.py` uses WebQA (Wikipedia text snippets
and Wikimedia Commons images; CC0) in the retrieval form of M-BEIR (`mteb/mbeir_webqa_task1` and
`task2` on Hugging Face). Unlike SciFact, COCO and DocVQA, text and images are in one collection, as
in our own sample set: image questions have to find images among thousands of text chunks, and text
questions must not be pulled to images. In WebQA an image comes with its title (often the name of the
place), so each image is uploaded as a small Word file with the title as text and the picture inside;
the worker stores the title and Gemini's description of the picture.

```bash
.venv/bin/python -I eval/run_webqa.py download   # ~315 MB: questions, 81 MB of text, only the needed image blocks
.venv/bin/python -I eval/run_webqa.py prepare    # 200 Word files (title + picture) + 5,201 text files
.venv/bin/python -I eval/run_webqa.py ingest     # ~200 Gemini calls (one per picture), ~45 minutes
.venv/bin/python -I eval/run_webqa.py            # vector vs hybrid, saved to eval/results/webqa-<timestamp>.json
.venv/bin/python -I eval/run_webqa.py delete     # remove the collection again
```

Collection `webqa`: 100 text questions (their ~200 answer snippets + 5,000 random other snippets) and
100 image questions (their 162 answer images + 38 other images), 5,401 files, all ingested
(2026-12-08, 200 Gemini calls, none failed).

| questions | search | recall@5 | nDCG@5 | MRR@10 | hit@1 |
|---|---|---|---|---|---|
| text | vector | 0.885 | 0.870 | 0.922 | 0.900 |
| text | hybrid | 0.915 | 0.905 | 0.940 | 0.920 |
| image | vector | 0.920 | 0.882 | 0.900 | 0.860 |
| image | hybrid | 0.930 | 0.911 | 0.934 | 0.910 |
| image, titles only (Gemini's descriptions ignored) | hybrid | 0.895 | 0.871 | 0.892 | 0.860 |

- Mixed collection works: no text question had an image as its top hit, and 95% of the image
  questions had an image on top (hybrid; 90% vector). Search 22–29 ms.
- Hybrid is better than vector for both kinds of question here.
- Gemini's picture descriptions add about 5 points of hit@1 over the titles alone: they answer
  questions about what's in the picture ("Where was the Russia flag on the Soyuz TMA-03M rocket?").
- Easier than the original WebQA: M-BEIR dropped WebQA's hand-picked look-alike distractors, so the
  other files here are random.

## Timings

The worker logs each file's stages (`download · extract/caption · embed · store · total`)
and stores them in `files.timings`. Every answer in the UI shows `embed · search · first words · gemini · total` ("first words" is
when the streamed answer starts to appear).
A text or Word file is processed in about 0.1 s, the 51-page sample PDF (105 chunks) in about 1 s,
an image caption takes 4–8 s, OCR of the 2-page scanned sample about 5 s, and describing the chart or diagram in a sample
document about 3–4 s (one Gemini call each). A Gemini answer takes about 1–3 s.
