# Document-image benchmark: ViDoRe DocVQA (500 scanned pages of real business documents: letters, forms,
# memos, reports; 451 questions, each labelled with the page that answers it). Can the system find the page?
#
#   .venv/bin/python -I eval/run_vidore.py prepare          -> pack the pages into scanned PDFs of 5 pages (100 files)
#                                                            and save the first 50 pages as plain images
#   .venv/bin/python -I eval/run_vidore.py ingest           -> upload the 100 PDFs into collection vidore-docvqa
#                                                            (Gemini OCR, 5 pages per call: ~100 calls, once)
#   .venv/bin/python -I eval/run_vidore.py ingest-captions  -> upload the 50 images into vidore-docvqa-captions
#                                                            (a normal image upload: 1 Gemini caption each, 50 calls)
#   .venv/bin/python -I eval/run_vidore.py                  -> score, save eval/results/vidore-<ts>.json (no Gemini)
#   .venv/bin/python -I eval/run_vidore.py delete           -> remove both collections again
#
# Data: https://huggingface.co/datasets/vidore/docvqa_test_subsampled_beir (ViDoRe benchmark, MIT licence on the
# dataset card; the pages come from DocVQA / the UCSF Industry Documents Library). Download once (292 MB):
#   mkdir -p eval/data/vidore-docvqa && cd eval/data/vidore-docvqa && \
#   B=https://huggingface.co/datasets/vidore/docvqa_test_subsampled_beir/resolve/main && \
#   curl -L -o queries.parquet $B/queries/test-00000-of-00001.parquet && \
#   curl -L -o qrels.parquet $B/qrels/test-00000-of-00001.parquet && \
#   curl -L -o corpus.parquet $B/corpus/test-00000-of-00001.parquet
#
# The retrieval unit is a page: a chunk's page = (PDF file, page number), mapped back to the dataset's page id.
# Metrics (ViDoRe reports nDCG@5): nDCG@5, recall@5, MRR@10, hit@1.
# Captions vs OCR: the same questions, limited to the first 50 pages, against (a) the OCR'd PDFs with the ranking
# limited to those 50 pages and (b) the 50 pages uploaded as plain images (a 2-3 sentence Gemini caption each).
import io
import json
import math
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common import Timer, embed  # noqa: E402
from query import retrieve  # noqa: E402
from store import connect  # noqa: E402

DATA = os.path.join(ROOT, "eval", "data", "vidore-docvqa")
PDFS = os.path.join(DATA, "pdfs")
IMAGES = os.path.join(DATA, "images")
LAYOUT = os.path.join(DATA, "layout.json")
COLLECTION = "vidore-docvqa"
CAPTIONS = "vidore-docvqa-captions"
PAGES_PER_PDF = 5
CAPTION_PAGES = 50
CHUNKS_FETCHED = 100
TOP = 10


def read(name, columns=None):
    import pyarrow.parquet as pq

    path = os.path.join(DATA, f"{name}.parquet")
    if not os.path.exists(path):
        sys.exit(f"eval/data/vidore-docvqa/{name}.parquet not found. See the download command at the top of this file.")
    return pq.read_table(path, columns=columns).to_pylist()


def load_questions():
    queries = {q["query-id"]: q["query"] for q in read("queries")}
    qrels = {}
    for r in read("qrels"):
        if r["score"] > 0 and r["query-id"] in queries:
            qrels.setdefault(r["query-id"], set()).add(r["corpus-id"])
    return queries, qrels


def load_layout():
    if not os.path.exists(LAYOUT):
        sys.exit("run: python -I eval/run_vidore.py prepare")
    with open(LAYOUT) as f:
        layout = json.load(f)
    # (file, page) -> corpus id; the caption images map file -> corpus id
    pages = {(p["file"], p["page"]): p["corpus_id"] for p in layout["pages"]}
    images = {i["file"]: i["corpus_id"] for i in layout["images"]}
    return layout, pages, images


def prepare():
    from PIL import Image

    from detect import check_file

    rows = read("corpus")
    os.makedirs(PDFS, exist_ok=True)
    os.makedirs(IMAGES, exist_ok=True)
    layout = {"pages": [], "images": []}
    for start in range(0, len(rows), PAGES_PER_PDF):
        group = rows[start:start + PAGES_PER_PDF]
        name = f"docvqa_{start // PAGES_PER_PDF + 1:03d}.pdf"
        pages = [Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB") for r in group]
        out = io.BytesIO()
        pages[0].save(out, "PDF", save_all=True, append_images=pages[1:], resolution=150)
        kind, error = check_file(out.getvalue(), name)
        if kind != "pdf" or error:
            sys.exit(f"{name}: {error or kind}")
        with open(os.path.join(PDFS, name), "wb") as f:
            f.write(out.getvalue())
        for n, r in enumerate(group, start=1):
            layout["pages"].append({"file": name, "page": n, "corpus_id": r["corpus-id"]})
    for r in rows[:CAPTION_PAGES]:
        data = r["image"]["bytes"]
        img = Image.open(io.BytesIO(data))
        ext = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}.get(img.format)
        if not ext:  # e.g. TIFF: store as PNG
            out = io.BytesIO()
            img.convert("RGB").save(out, "PNG")
            data, ext = out.getvalue(), "png"
        name = f"docvqa_page_{r['corpus-id']}.{ext}"
        kind, error = check_file(data, name)
        if kind != "image" or error:
            sys.exit(f"{name}: {error or kind}")
        with open(os.path.join(IMAGES, name), "wb") as f:
            f.write(data)
        layout["images"].append({"file": name, "corpus_id": r["corpus-id"]})
    with open(LAYOUT, "w") as f:
        json.dump(layout, f, indent=1)
    size = sum(os.path.getsize(os.path.join(PDFS, n)) for n in os.listdir(PDFS)) / 1e6
    print(f"{len(rows)} pages -> {len(os.listdir(PDFS))} PDFs ({size:.0f} MB) in {os.path.relpath(PDFS, ROOT)}, "
          f"{len(layout['images'])} images in {os.path.relpath(IMAGES, ROOT)}")


def status_counts(collection):
    with connect() as conn:
        return dict(conn.execute(
            "SELECT status, count(*) FROM files WHERE collection = %s GROUP BY status", (collection,)
        ).fetchall())


def ingest(folder, names, collection, what):
    from upload import ensure_bucket, upload_bytes

    ensure_bucket()
    start = time.time()
    results = {}
    for name in names:
        with open(os.path.join(folder, name), "rb") as f:
            _, result = upload_bytes(f.read(), name, collection)
        results[result] = results.get(result, 0) + 1
    print("upload results:", results)
    print(f"waiting for the worker ({what}, a few seconds per Gemini call)...")
    while True:
        counts = status_counts(collection)
        busy = counts.get("queued", 0) + counts.get("processing", 0)
        print(f"  done {counts.get('done', 0)}, failed {counts.get('failed', 0)}, waiting {busy}", flush=True)
        if not busy:
            break
        time.sleep(15)
    print(f"finished in {time.time() - start:.0f} s")
    if counts.get("failed"):
        print("some files failed (often the Gemini rate limit): retry them in the UI, or run ingest again later")


def delete():
    from store import delete_file

    for collection in (COLLECTION, CAPTIONS):
        with connect() as conn:
            ids = [r[0] for r in conn.execute("SELECT file_id FROM files WHERE collection = %s", (collection,))]
        for fid in ids:
            delete_file(fid)
        print(f"collection {collection} removed ({len(ids)} files)")


def ndcg(ranked, relevant, k):
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in relevant)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal


def scores(ranked, relevant):
    first = next((i + 1 for i, d in enumerate(ranked) if d in relevant), None)
    return {
        "ndcg@5": ndcg(ranked, relevant, 5),
        "recall@5": len(relevant & set(ranked[:5])) / len(relevant),
        "mrr@10": 1 / first if first and first <= TOP else 0.0,
        "hit@1": 1.0 if first == 1 else 0.0,
    }


def summarize(rows):
    s = {m: round(statistics.mean(r[m] for r in rows), 4) for m in ("ndcg@5", "recall@5", "mrr@10", "hit@1")}
    s["questions"] = len(rows)
    if "ms" in rows[0]:
        s["latency_ms_mean"] = round(statistics.mean(r["ms"] for r in rows), 1)
    return s


def evaluate(collection, to_page, questions, keep=None):
    """Rank pages for each question. to_page(chunk) -> corpus id or None; keep: only these corpus ids count."""
    rows = []
    for qid, (question, relevant) in questions.items():
        timer = Timer()
        chunks = retrieve(question, CHUNKS_FETCHED, timer, collection=collection)
        ranked = [p for p in dict.fromkeys(to_page(c) for c in chunks) if p is not None and (keep is None or p in keep)]
        rows.append({"id": qid, **scores(ranked[:TOP], relevant), "ms": timer.ms["embed"] + timer.ms["search"]})
    return rows


def print_line(label, s):
    print(f"{label:34} nDCG@5 {s['ndcg@5']:.3f}  recall@5 {s['recall@5']:.3f}  MRR@10 {s['mrr@10']:.3f}  "
          f"hit@1 {s['hit@1']:.3f}  ({s['questions']} questions)")


def main():
    if "delete" in sys.argv[1:]:
        delete()
        return
    if "prepare" in sys.argv[1:]:
        prepare()
        return
    layout, pages, images = load_layout()
    if "ingest" in sys.argv[1:]:
        ingest(PDFS, sorted({p["file"] for p in layout["pages"]}), COLLECTION, "Gemini OCR, 5 pages per call")
        return
    if "ingest-captions" in sys.argv[1:]:
        ingest(IMAGES, [i["file"] for i in layout["images"]], CAPTIONS, "one Gemini caption per image")
        return

    counts = status_counts(COLLECTION)
    if counts.get("queued", 0) + counts.get("processing", 0) or not counts.get("done"):
        sys.exit(f"collection {COLLECTION}: {counts}. Run: python -I eval/run_vidore.py ingest (and wait)")
    with connect() as conn:
        failed = [r[0] for r in conn.execute(
            "SELECT filename FROM files WHERE collection = %s AND status <> 'done'", (COLLECTION,))]
        stored = {(f, p) for f, p in conn.execute(
            "SELECT DISTINCT f.filename, c.page FROM chunks c JOIN files f USING (file_id) WHERE f.collection = %s",
            (COLLECTION,))}
    if failed:
        print(f"not ingested (failed): {', '.join(failed)}")
    missing = [cid for key, cid in pages.items() if key not in stored]
    print(f"pages with no text after OCR: {len(missing)} of {len(pages)}")

    queries, qrels = load_questions()
    questions = {q: (queries[q], rel) for q, rel in qrels.items()}
    embed(["warm up"])
    results = {}

    rows = evaluate(COLLECTION, lambda c: pages.get((c["file"], c["page"])), questions)
    results["ocr_all_pages"] = {"summary": summarize(rows), "queries": rows}
    print_line(f"OCR, all {len(pages)} pages", results["ocr_all_pages"]["summary"])
    lost = {cid for (f, _), cid in pages.items() if f in failed}
    if lost:  # questions about pages of failed files can't be found: score them apart too
        kept = {q: v for q, v in questions.items() if not v[1] & lost}
        rows = evaluate(COLLECTION, lambda c: pages.get((c["file"], c["page"])), kept)
        results["ocr_ingested_pages"] = {"summary": summarize(rows), "queries": rows}
        print_line(f"OCR, {len(pages) - len(lost)} ingested pages", results["ocr_ingested_pages"]["summary"])

    if status_counts(CAPTIONS).get("done"):
        subset = set(images.values())
        sub_questions = {q: v for q, v in questions.items() if v[1] <= subset}
        rows = evaluate(COLLECTION, lambda c: pages.get((c["file"], c["page"])), sub_questions, keep=subset)
        results["ocr_50_pages"] = {"summary": summarize(rows), "queries": rows}
        rows = evaluate(CAPTIONS, lambda c: images.get(c["file"]), sub_questions)
        results["captions_50_pages"] = {"summary": summarize(rows), "queries": rows}
        print_line(f"OCR, first {len(subset)} pages", results["ocr_50_pages"]["summary"])
        print_line(f"image captions, same {len(subset)} pages", results["captions_50_pages"]["summary"])
    else:
        print(f"(no {CAPTIONS} collection: run ingest-captions for the captions vs OCR comparison)")
    print(f"latency {results['ocr_all_pages']['summary']['latency_ms_mean']} ms per search")

    config = {"dataset": "ViDoRe DocVQA (vidore/docvqa_test_subsampled_beir)", "pages": len(pages),
              "questions": len(questions), "pages_per_pdf": PAGES_PER_PDF, "chunks_fetched": CHUNKS_FETCHED,
              "pages_without_text": len(missing), "failed_files": failed, "embedding_model": "all-MiniLM-L6-v2"}
    if "--no-save" not in sys.argv:
        path = os.path.join(ROOT, "eval", "results", time.strftime("vidore-%Y%m%d-%H%M%S") + ".json")
        with open(path, "w") as f:
            json.dump({"config": config, "results": results}, f, indent=2)
        print(f"saved {os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    main()
