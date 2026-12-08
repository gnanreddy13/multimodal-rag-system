# Mixed text + image benchmark: WebQA (Wikipedia text snippets and Wikimedia Commons images, open-domain
# questions), in the retrieval form of M-BEIR: task 1 = question -> text snippet, task 2 = question -> image with
# its title. One collection holds both, so it tests what the other benchmarks don't: image questions have to
# find images among thousands of text chunks, and text questions must not be pulled to images.
#
#   .venv/bin/python -I eval/run_webqa.py download   -> questions + links (< 1 MB), the text snippets (81 MB) and
#                                                     only the image blocks needed (~300 MB of the 7.4 GB file)
#   .venv/bin/python -I eval/run_webqa.py prepare    -> 100 text + 100 image questions; 200 images saved as Word
#                                                     files (title + picture), ~5,200 snippets as .txt files
#   .venv/bin/python -I eval/run_webqa.py ingest     -> upload all into collection webqa (1 Gemini call per image
#                                                     document: ~200 calls; run again to retry failed files)
#   .venv/bin/python -I eval/run_webqa.py            -> score vector vs hybrid, save eval/results/webqa-<ts>.json
#   .venv/bin/python -I eval/run_webqa.py delete     -> remove the collection again
#
# Data: https://huggingface.co/datasets/mteb/mbeir_webqa_task1 and ..._task2 (M-BEIR / UniIR version of WebQA;
# WebQA itself is CC0-1.0: https://github.com/WebQnA/WebQA; images from Wikimedia Commons, own licences).
# A candidate in task 2 is an image together with its title, so each image is uploaded as a small Word file
# with the title as text and the picture inside (the worker stores the title and Gemini's description).
# M-BEIR dropped WebQA's hand-picked look-alike distractors; ours are random, so this is easier than WebQA.
# Metrics: recall@5 (what M-BEIR reports for WebQA), nDCG@5, MRR@10, hit@1, per task.
import io
import json
import os
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from common import Timer, embed  # noqa: E402
from query import retrieve  # noqa: E402
from run_vidore import scores, status_counts, summarize  # noqa: E402
from store import connect  # noqa: E402

DATA = os.path.join(ROOT, "eval", "data", "webqa")
DOCS = os.path.join(DATA, "files")
LAYOUT = os.path.join(DATA, "layout.json")
HF = "https://huggingface.co/datasets/mteb/mbeir_webqa_{task}/resolve/main/"
IMAGE_PARTS = ["corpus-00000-of-00002.parquet", "corpus-00001-of-00002.parquet"]
COLLECTION = "webqa"
QUESTIONS_PER_TASK = 100
IMAGE_CANDIDATES = 110  # image questions to fetch: a few may have unusable pictures
IMAGE_FILES = 200  # answer images + random other images from the same blocks (1 Gemini call each)
TEXT_DISTRACTORS = 5000
IMAGE_SIDE = 1024  # pictures are shrunk to this before going into the Word file
CHUNKS_FETCHED = 100
SEED = 42


class HTTPFile(io.RawIOBase):
    """A read-only file over HTTP range requests: pyarrow only downloads the parts it reads."""

    def __init__(self, url, size=None):
        self.url, self.pos, self.size = url, 0, size
        if size is None:
            with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
                self.size, self.url = int(r.headers["Content-Length"]), r.url

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        for attempt in range(4):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def fetch(url, path):
    if os.path.exists(path):
        return
    tmp = path + ".part"
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, path)
    print(f"  {os.path.relpath(path, ROOT)}: {os.path.getsize(path) / 1e6:.1f} MB")


def read(name, columns=None):
    import pyarrow.parquet as pq

    path = os.path.join(DATA, name)
    if not os.path.exists(path):
        sys.exit(f"{os.path.relpath(path, ROOT)} not found: run python -I eval/run_webqa.py download")
    return pq.read_table(path, columns=columns).to_pylist()


def load_task(task):
    queries = {q["id"]: q["text"] for q in read(f"{task}-query.parquet", ["id", "text"])}
    qrels = {}
    for r in read(f"{task}-qrels.parquet"):
        if r["score"] > 0 and r["query-id"] in queries:
            qrels.setdefault(r["query-id"], set()).add(r["corpus-id"])
    return queries, qrels


def download():
    import pyarrow as pa
    import pyarrow.parquet as pq

    os.makedirs(DATA, exist_ok=True)
    for task in ("task1", "task2"):
        base = HF.format(task=task)
        fetch(base + "query-00000-of-00001.parquet", os.path.join(DATA, f"{task}-query.parquet"))
        fetch(base + "qrels-00000-of-00001.parquet", os.path.join(DATA, f"{task}-qrels.parquet"))
    fetch(HF.format(task="task1") + "corpus-00000-of-00001.parquet", os.path.join(DATA, "task1-corpus.parquet"))

    out_path = os.path.join(DATA, "task2-images.parquet")
    if os.path.exists(out_path):
        print("images already downloaded")
        return
    queries, qrels = load_task("task2")
    picked = random.Random(SEED).sample(sorted(qrels), IMAGE_CANDIDATES)
    wanted = set().union(*(qrels[q] for q in picked))
    tables = []
    for part in IMAGE_PARTS:
        url = HF.format(task="task2") + part
        first = HTTPFile(url)
        meta = pq.ParquetFile(first).metadata

        def ids(i):  # only the id column of block i (a few KB)
            f = pq.ParquetFile(HTTPFile(first.url, first.size), metadata=meta)
            return i, f.read_row_group(i, columns=["id"]).column(0).to_pylist()

        print(f"{part}: finding the needed blocks among {meta.num_row_groups}...", flush=True)
        with ThreadPoolExecutor(16) as pool:
            blocks = sorted(i for i, block_ids in pool.map(ids, range(meta.num_row_groups)) if wanted & set(block_ids))

        def rows(i):
            f = pq.ParquetFile(HTTPFile(first.url, first.size), metadata=meta)
            return f.read_row_group(i, columns=["id", "text", "image"])

        with ThreadPoolExecutor(8) as pool:
            for t in pool.map(rows, blocks):
                tables.append(t)
        print(f"  {len(blocks)} blocks downloaded", flush=True)
    table = pa.concat_tables(tables)
    pq.write_table(table, out_path)
    found = wanted & set(table.column("id").to_pylist())
    print(f"images: {table.num_rows} rows ({os.path.getsize(out_path) / 1e6:.0f} MB) in "
          f"{os.path.relpath(out_path, ROOT)}; {len(found)}/{len(wanted)} answer images found")


def picture(data):
    """The image as RGB, shrunk to IMAGE_SIDE, or None if it can't be read or is too small to describe."""
    from PIL import Image

    from extract import worth_describing

    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception:
        return None
    if not worth_describing(*img.size):
        return None
    img = img.convert("RGB")
    img.thumbnail((IMAGE_SIDE, IMAGE_SIDE))
    return img


def file_name(corpus_id, kind):
    return f"webqa_{kind}_{corpus_id.replace(':', '_')}." + ("docx" if kind == "img" else "txt")


def prepare():
    from fixtures import make_docx

    from detect import check_file

    rng = random.Random(SEED)
    os.makedirs(DOCS, exist_ok=True)
    layout = {"files": {}, "questions": {}}

    # image questions: the first 100 of the downloaded ones whose answer pictures are all usable
    queries, qrels = load_task("task2")
    rows = {r["id"]: r for r in read("task2-images.parquet")}
    pictures = {}
    for qid in random.Random(SEED).sample(sorted(qrels), IMAGE_CANDIDATES):
        if len(layout["questions"]) == QUESTIONS_PER_TASK:
            break
        imgs = {c: picture(rows[c]["image"]["bytes"]) if c in rows else None for c in qrels[qid]}
        if all(imgs.values()):
            pictures.update(imgs)
            layout["questions"][qid] = {"task": "image", "question": queries[qid], "relevant": sorted(qrels[qid])}
    taken = set(pictures) | set().union(*qrels.values())  # never use another question's answer as a distractor
    others = [c for c in sorted(rows) if c not in taken]
    rng.shuffle(others)
    for c in others:
        if len(pictures) >= IMAGE_FILES:
            break
        img = picture(rows[c]["image"]["bytes"])
        if img:
            pictures[c] = img
    for c, img in pictures.items():
        name = file_name(c, "img")
        data = make_docx([rows[c]["text"].strip() or "No caption."], images=[img])
        kind, error = check_file(data, name)
        if kind != "docx" or error:
            sys.exit(f"{name}: {error or kind}")
        with open(os.path.join(DOCS, name), "wb") as f:
            f.write(data)
        layout["files"][name] = c

    # text questions: 100 random ones, their snippets + 5,000 random other snippets
    queries, qrels = load_task("task1")
    picked = rng.sample(sorted(qrels), QUESTIONS_PER_TASK)
    for qid in picked:
        layout["questions"][qid] = {"task": "text", "question": queries[qid], "relevant": sorted(qrels[qid])}
    corpus = {r["id"]: r["text"] for r in read("task1-corpus.parquet", ["id", "text"])}
    needed = set().union(*(qrels[q] for q in picked))
    others = [c for c in rng.sample(sorted(corpus), TEXT_DISTRACTORS + len(needed)) if c not in needed]
    for c in sorted(needed) + others[:TEXT_DISTRACTORS]:
        name = file_name(c, "txt")
        with open(os.path.join(DOCS, name), "w") as f:
            f.write(corpus[c].strip() + "\n")
        layout["files"][name] = c
    with open(LAYOUT, "w") as f:
        json.dump(layout, f, indent=1)
    n_img = sum(1 for n in layout["files"] if n.endswith(".docx"))
    print(f"{len(layout['questions'])} questions ({sum(q['task'] == 'image' for q in layout['questions'].values())} "
          f"image), {n_img} Word files with pictures, {len(layout['files']) - n_img} text files in "
          f"{os.path.relpath(DOCS, ROOT)}")


def load_layout():
    if not os.path.exists(LAYOUT):
        sys.exit("run: python -I eval/run_webqa.py prepare")
    with open(LAYOUT) as f:
        return json.load(f)


def ingest(layout):
    from upload import ensure_bucket, upload_bytes

    ensure_bucket()
    start = time.time()
    results = {}
    # text first (no Gemini, fast), then the Word files (one Gemini call each)
    for name in sorted(layout["files"], key=lambda n: (n.endswith(".docx"), n)):
        with open(os.path.join(DOCS, name), "rb") as f:
            _, result = upload_bytes(f.read(), name, COLLECTION)
        results[result] = results.get(result, 0) + 1
    print("upload results:", results)
    print("waiting for the worker (text files are quick, each Word file is one Gemini call)...")
    while True:
        counts = status_counts(COLLECTION)
        busy = counts.get("queued", 0) + counts.get("processing", 0)
        print(f"  done {counts.get('done', 0)}, failed {counts.get('failed', 0)}, waiting {busy}", flush=True)
        if not busy:
            break
        time.sleep(30)
    print(f"finished in {time.time() - start:.0f} s")
    if counts.get("failed"):
        print("some files failed (often Gemini's limits): run ingest again later to retry them")


def rank(chunks, files, figures=True):
    """Corpus ids in order of their best chunk. figures=False ignores Gemini's picture descriptions."""
    ranked = []
    for c in chunks:
        if not figures and c["content"].startswith("Figure"):
            continue
        cid = files.get(c["file"])
        if cid is not None and cid not in ranked:
            ranked.append(cid)
    return ranked


def evaluate(layout, mode):
    files = layout["files"]
    rows = []
    for qid, q in layout["questions"].items():
        timer = Timer()
        chunks = retrieve(q["question"], CHUNKS_FETCHED, timer, mode=mode, collection=COLLECTION)
        relevant = set(q["relevant"])
        ranked = rank(chunks, files)
        row = {"id": qid, "task": q["task"], **scores(ranked[:10], relevant),
               "ms": timer.ms["embed"] + timer.ms["search"],
               "top_is_image": bool(ranked) and next(n for n, c in files.items() if c == ranked[0]).endswith(".docx")}
        if q["task"] == "image":
            row["titles_only"] = scores(rank(chunks, files, figures=False)[:10], relevant)
        rows.append(row)
    return rows


def print_line(label, s):
    print(f"  {label:28} recall@5 {s['recall@5']:.3f}  nDCG@5 {s['ndcg@5']:.3f}  MRR@10 {s['mrr@10']:.3f}  "
          f"hit@1 {s['hit@1']:.3f}  ({s['questions']} questions)")


def delete():
    from store import delete_file

    with connect() as conn:
        ids = [r[0] for r in conn.execute("SELECT file_id FROM files WHERE collection = %s", (COLLECTION,))]
    for fid in ids:
        delete_file(fid)
    print(f"collection {COLLECTION} removed ({len(ids)} files)")


def main():
    args = sys.argv[1:]
    if "download" in args:
        return download()
    if "prepare" in args:
        return prepare()
    if "delete" in args:
        return delete()
    layout = load_layout()
    if "ingest" in args:
        return ingest(layout)

    counts = status_counts(COLLECTION)
    if counts.get("queued", 0) + counts.get("processing", 0) or not counts.get("done"):
        sys.exit(f"collection {COLLECTION}: {counts}. Run: python -I eval/run_webqa.py ingest (and wait)")
    with connect() as conn:
        failed = [r[0] for r in conn.execute(
            "SELECT filename FROM files WHERE collection = %s AND status <> 'done'", (COLLECTION,))]
    if failed:
        print(f"not ingested ({len(failed)}): {', '.join(failed[:10])}{' ...' if len(failed) > 10 else ''}")
    embed(["warm up"])
    results = {}
    for mode in ("vector", "hybrid"):
        rows = evaluate(layout, mode)
        out = {"queries": rows}
        print(mode)
        for task in ("text", "image"):
            part = [r for r in rows if r["task"] == task]
            out[task] = summarize(part)
            out[task]["top_is_image"] = round(sum(r["top_is_image"] for r in part) / len(part), 4)
            print_line(f"{task} questions", out[task])
        image_rows = [r for r in rows if r["task"] == "image"]
        out["image_titles_only"] = summarize([{**r["titles_only"], "id": r["id"]} for r in image_rows])
        print_line("image q., titles only", out["image_titles_only"])
        print(f"  top hit is an image: text questions {out['text']['top_is_image']:.0%}, "
              f"image questions {out['image']['top_is_image']:.0%}; latency {out['text']['latency_ms_mean']} ms")
        results[mode] = out

    config = {"dataset": "WebQA (M-BEIR tasks 1 and 2, mteb/mbeir_webqa_task1/2)", "seed": SEED,
              "files": len(layout["files"]), "questions": len(layout["questions"]), "failed_files": failed,
              "chunks_fetched": CHUNKS_FETCHED, "embedding_model": "all-MiniLM-L6-v2"}
    if "--no-save" not in args:
        path = os.path.join(ROOT, "eval", "results", time.strftime("webqa-%Y%m%d-%H%M%S") + ".json")
        with open(path, "w") as f:
            json.dump({"config": config, "results": results}, f, indent=2)
        print(f"saved {os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    main()
