# Shared helpers for the benchmark scripts (run_beir, run_coco, run_vidore, run_webqa): upload files into a
# collection and wait for the worker, check and delete a collection, ranking metrics, save a run.
import json
import math
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from store import connect  # noqa: E402

METRICS_AT_5 = ("ndcg@5", "recall@5", "mrr@10", "hit@1")


def status_counts(collection):
    """{'done': n, 'failed': n, ...} for the files of a collection."""
    with connect() as conn:
        return dict(conn.execute(
            "SELECT status, count(*) FROM files WHERE collection = %s GROUP BY status", (collection,)
        ).fetchall())


def filenames(collection, done=True):
    """Names of the collection's files that are done (done=True) or not done (failed, waiting)."""
    with connect() as conn:
        return [r[0] for r in conn.execute(
            f"SELECT filename FROM files WHERE collection = %s AND status {'=' if done else '<>'} 'done'",
            (collection,))]


def ingest(items, collection, what, poll=15):
    """Upload (filename, bytes) pairs through the normal pipeline, then wait until the worker has processed
    them all. Re-uploading a file that failed before retries it; one that is done is skipped."""
    from upload import ensure_bucket, upload_bytes

    ensure_bucket()
    start = time.time()
    results = {}
    for i, (name, data) in enumerate(items, 1):
        _, result = upload_bytes(data, name, collection)
        results[result] = results.get(result, 0) + 1
        if i % 1000 == 0:
            print(f"uploaded {i}", flush=True)
    print("upload results:", results)
    print(f"waiting for the worker ({what})...")
    while True:
        counts = status_counts(collection)
        busy = counts.get("queued", 0) + counts.get("processing", 0)
        print(f"  done {counts.get('done', 0)}, failed {counts.get('failed', 0)}, waiting {busy}", flush=True)
        if not busy:
            break
        time.sleep(poll)
    print(f"finished in {time.time() - start:.0f} s")
    if counts.get("failed"):
        print("some files failed (often Gemini's limits): run ingest again later to retry them")


def files_in(folder, names):
    """(filename, bytes) pairs for ingest(), read one at a time."""
    for name in names:
        with open(os.path.join(folder, name), "rb") as f:
            yield name, f.read()


def delete_collection(collection):
    """Remove every file of a collection (database rows and MinIO objects)."""
    from store import delete_file

    with connect() as conn:
        ids = [r[0] for r in conn.execute("SELECT file_id FROM files WHERE collection = %s", (collection,))]
    for i, fid in enumerate(ids, 1):
        delete_file(fid)
        if i % 1000 == 0:
            print(f"deleted {i}/{len(ids)}", flush=True)
    print(f"collection {collection} removed ({len(ids)} files)")


def ndcg(ranked, relevant, k=10):
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in relevant)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal


def scores(ranked, relevant, top=10):
    """Metrics for one question: ranked = document ids, best first; relevant = the right ids."""
    first = next((i + 1 for i, d in enumerate(ranked) if d in relevant), None)
    return {
        "ndcg@5": ndcg(ranked, relevant, 5),
        "recall@5": len(relevant & set(ranked[:5])) / len(relevant),
        "mrr@10": 1 / first if first and first <= top else 0.0,
        "hit@1": 1.0 if first == 1 else 0.0,
    }


def summarize(rows, metrics=METRICS_AT_5):
    """Mean of each metric over the questions (+ mean search latency if the rows have 'ms')."""
    s = {m: round(statistics.mean(r[m] for r in rows), 4) for m in metrics}
    s["questions"] = len(rows)
    if "ms" in rows[0]:
        s["latency_ms_mean"] = round(statistics.mean(r["ms"] for r in rows), 1)
    return s


def modes():
    """Search modes to score: --mode vector|hybrid, else both."""
    return [sys.argv[sys.argv.index("--mode") + 1]] if "--mode" in sys.argv else ["vector", "hybrid"]


def save(prefix, config, results):
    """eval/results/<prefix>-<timestamp>.json, unless --no-save was given."""
    if "--no-save" in sys.argv:
        return
    path = os.path.join(ROOT, "eval", "results", time.strftime(f"{prefix}-%Y%m%d-%H%M%S") + ".json")
    with open(path, "w") as f:
        json.dump({"config": config, "results": results}, f, indent=2)
    print(f"saved {os.path.relpath(path, ROOT)}")
