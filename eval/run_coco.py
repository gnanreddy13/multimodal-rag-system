# Image benchmark: text-to-image search on 200 MS-COCO images, each with 5 descriptions written by
# people (1,000 search queries). Does a description find its image?
#
#   .venv/bin/python eval/run_coco.py download   -> the first 200 test images (~35 MB) into eval/data/coco/images/
#   .venv/bin/python eval/run_coco.py ingest     -> upload them through the normal pipeline into collection coco-200
#                                                   (Gemini writes a caption per image: ~200 calls, once)
#   .venv/bin/python eval/run_coco.py            -> score vector and hybrid search, save eval/results/coco-<ts>.json
#   .venv/bin/python eval/run_coco.py delete     -> remove the coco-200 collection again
#
# Data: the standard COCO "Karpathy" test split (5,000 images; descriptions CC BY 4.0, images under their
# Flickr licenses), from a Hugging Face copy (yerevann/coco-karpathy, 1 MB parquet file with image URLs and
# descriptions). Download it once:
#   mkdir -p eval/data/coco && curl -L -o eval/data/coco/test.parquet \
#     https://huggingface.co/datasets/yerevann/coco-karpathy/resolve/main/data/test-00000-of-00001.parquet
#
# Metrics: recall@1/5/10 = share of descriptions whose image is ranked 1st / in the top 5 / top 10, and MRR.
# Bigger collections are harder (more look-alike images), so the same descriptions are also scored against
# only the first 50 and 100 images; that shows the trend without more Gemini calls. In hybrid mode a search
# returns at most 40 results, so an image ranked below that counts as not found in the smaller subsets too.
import json
import os
import re
import statistics
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common import Timer, embed  # noqa: E402
from query import retrieve  # noqa: E402
from store import connect  # noqa: E402

DATA = os.path.join(ROOT, "eval", "data", "coco")
IMAGES = os.path.join(DATA, "images")
COLLECTION = "coco-200"
N_IMAGES = 200
SUBSETS = (50, 100, 200)
URL = re.compile(r"http://images\.cocodataset\.org/val2014/COCO_val2014_(\d{12})\.jpg")


def load():
    """The first N_IMAGES test images: [{'name': 'coco_391895.jpg', 'url': ..., 'sentences': [5 strings]}]."""
    path = os.path.join(DATA, "test.parquet")
    if not os.path.exists(path):
        sys.exit("eval/data/coco/test.parquet not found. See the download command at the top of this file.")
    import pyarrow.parquet as pq

    rows = pq.read_table(path, columns=["url", "cocoid", "sentences"]).slice(0, N_IMAGES).to_pylist()
    return [{"name": f"coco_{r['cocoid']}.jpg", "url": r["url"], "sentences": [s.strip() for s in r["sentences"]]}
            for r in rows]


def download(images):
    from detect import check_file

    os.makedirs(IMAGES, exist_ok=True)
    total = 0
    for i, img in enumerate(images, 1):
        path = os.path.join(IMAGES, img["name"])
        if os.path.exists(path):
            continue
        if not URL.fullmatch(img["url"]):  # only COCO's own image server
            sys.exit(f"unexpected URL, stopping: {img['url']}")
        with urllib.request.urlopen(img["url"], timeout=30) as r:
            data = r.read()
        kind, error = check_file(data, img["name"])
        if kind != "image" or error:
            sys.exit(f"{img['name']} is not a usable image ({error or kind}), stopping")
        with open(path, "wb") as f:
            f.write(data)
        total += len(data)
        if i % 50 == 0:
            print(f"downloaded {i}/{len(images)}")
    print(f"done: {len(os.listdir(IMAGES))} images in eval/data/coco/images ({total / 1e6:.1f} MB new)")


def status_counts():
    with connect() as conn:
        return dict(conn.execute(
            "SELECT status, count(*) FROM files WHERE collection = %s GROUP BY status", (COLLECTION,)
        ).fetchall())


def ingest(images):
    from upload import ensure_bucket, upload_bytes

    ensure_bucket()
    start = time.time()
    results = {}
    for img in images:
        with open(os.path.join(IMAGES, img["name"]), "rb") as f:
            _, result = upload_bytes(f.read(), img["name"], COLLECTION)
        results[result] = results.get(result, 0) + 1
    print("upload results:", results)
    print("waiting for the worker (one Gemini caption per image, a few seconds each)...")
    while True:
        counts = status_counts()
        busy = counts.get("queued", 0) + counts.get("processing", 0)
        print(f"  done {counts.get('done', 0)}, failed {counts.get('failed', 0)}, waiting {busy}", flush=True)
        if not busy:
            break
        time.sleep(15)
    print(f"finished in {time.time() - start:.0f} s")
    if counts.get("failed"):
        print("some images failed (often the Gemini rate limit): retry them in the UI, or run ingest again later")


def delete():
    from store import delete_file

    with connect() as conn:
        ids = [r[0] for r in conn.execute("SELECT file_id FROM files WHERE collection = %s", (COLLECTION,))]
    for fid in ids:
        delete_file(fid)
    print(f"collection {COLLECTION} removed ({len(ids)} files)")


def evaluate(mode, images):
    """Rank of each description's image, among all 200 and among the first 50 / 100."""
    order = {img["name"]: i for i, img in enumerate(images)}  # position in the dataset: subset membership
    rows = []
    for img in images:
        for sentence in img["sentences"]:
            timer = Timer()
            ranked = [c["file"] for c in retrieve(sentence, N_IMAGES, timer, mode=mode, collection=COLLECTION)]
            row = {"image": img["name"], "query": sentence, "ms": timer.ms["embed"] + timer.ms["search"]}
            for n in SUBSETS:
                if order[img["name"]] < n:
                    in_subset = [f for f in ranked if order.get(f, n) < n]
                    row[f"rank@{n}"] = in_subset.index(img["name"]) + 1 if img["name"] in in_subset else None
            rows.append(row)

    def recall(n, k):
        rs = [r for r in rows if f"rank@{n}" in r]
        return round(sum(1 for r in rs if r[f"rank@{n}"] and r[f"rank@{n}"] <= k) / len(rs), 4)

    def mrr(n):
        rs = [r for r in rows if f"rank@{n}" in r]
        return round(sum(1 / r[f"rank@{n}"] for r in rs if r[f"rank@{n}"]) / len(rs), 4)

    summary = {
        f"{n} images": {"queries": sum(1 for r in rows if f"rank@{n}" in r), "recall@1": recall(n, 1),
                        "recall@5": recall(n, 5), "recall@10": recall(n, 10), "mrr": mrr(n)}
        for n in SUBSETS
    }
    summary["latency_ms_mean"] = round(statistics.mean(r["ms"] for r in rows), 1)
    return summary, rows


def main():
    if "delete" in sys.argv[1:]:
        delete()
        return
    images = load()
    if "download" in sys.argv[1:]:
        download(images)
        return
    if "ingest" in sys.argv[1:]:
        ingest(images)
        return

    counts = status_counts()
    if counts.get("queued", 0) + counts.get("processing", 0) or not counts.get("done"):
        sys.exit(f"collection {COLLECTION}: {counts}. Run: python eval/run_coco.py ingest (and wait for the worker)")
    # images Gemini couldn't caption (e.g. blocked by its safety filter) can't be found; leave them out
    with connect() as conn:
        done = {r[0] for r in conn.execute(
            "SELECT filename FROM files WHERE collection = %s AND status = 'done'", (COLLECTION,))}
    excluded = [i["name"] for i in images if i["name"] not in done]
    if excluded:
        print(f"left out (not captioned): {', '.join(excluded)}")
    images = [i for i in images if i["name"] in done]

    modes = [sys.argv[sys.argv.index("--mode") + 1]] if "--mode" in sys.argv else ["vector", "hybrid"]
    embed(["warm up"])
    results = {}
    for mode in modes:
        summary, rows = evaluate(mode, images)
        results[mode] = {"summary": summary, "queries": rows}
        print(f"{mode}:")
        for n in SUBSETS:
            s = summary[f"{n} images"]
            print(f"  {n:3} images ({s['queries']:4} descriptions): recall@1 {s['recall@1']:.3f}  "
                  f"recall@5 {s['recall@5']:.3f}  recall@10 {s['recall@10']:.3f}  MRR {s['mrr']:.3f}")
        print(f"  latency {summary['latency_ms_mean']} ms per search")

    config = {"dataset": "MS-COCO Karpathy test split, first 200 images", "images": len(images),
              "excluded_not_captioned": excluded,
              "queries": sum(len(i["sentences"]) for i in images), "image_search": "Gemini caption -> MiniLM",
              "embedding_model": "all-MiniLM-L6-v2"}
    if "--no-save" not in sys.argv:
        path = os.path.join(ROOT, "eval", "results", time.strftime("coco-%Y%m%d-%H%M%S") + ".json")
        with open(path, "w") as f:
            json.dump({"config": config, "results": results}, f, indent=2)
        print(f"saved {os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    main()
