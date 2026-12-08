# Public benchmark: BEIR SciFact (5,183 scientific abstracts, 300 test claims with labelled relevant
# abstracts). Search only, so no Gemini calls.
#
#   .venv/bin/python eval/run_beir.py ingest          -> upload every abstract through the normal pipeline
#                                                        (MinIO -> Kafka -> worker) into collection beir-scifact
#   .venv/bin/python eval/run_beir.py                 -> score vector and hybrid search, save eval/results/beir-<ts>.json
#   .venv/bin/python eval/run_beir.py --mode hybrid   -> one mode only
#   .venv/bin/python eval/run_beir.py delete          -> remove the beir-scifact collection again (DB rows + MinIO objects)
#
# Data: eval/data/scifact/ (from the BEIR project, https://github.com/beir-cellar/beir; SciFact is CC BY-NC).
# Download once (2.8 MB):
#   curl -L -o eval/data/scifact.zip https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
#   (cd eval/data && unzip scifact.zip && rm scifact.zip)
#
# Our search returns chunks; an abstract can have several. A document's rank is the rank of its best
# chunk, so we fetch 50 chunks and keep the first 10 distinct abstracts. Metrics (standard BEIR ones):
#   nDCG@10   : ranking quality of the top 10, 1.0 = all relevant abstracts at the very top
#   recall@10 : share of the relevant abstracts that are in the top 10
#   MRR@10    : 1 / rank of the first relevant abstract
#   hit@1     : share of claims whose top abstract is relevant
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval"))

from bench import delete_collection, ingest, modes, ndcg, save, status_counts  # noqa: E402
from common import CHUNKING, CHUNK_OVERLAP, CHUNK_WORDS, Timer, embed  # noqa: E402
from query import retrieve  # noqa: E402
from store import connect  # noqa: E402

DATA = os.path.join(ROOT, "eval", "data", "scifact")
COLLECTION = "beir-scifact"
CHUNKS_FETCHED = 50
TOP = 10


def read_jsonl(name):
    with open(os.path.join(DATA, name)) as f:
        return [json.loads(line) for line in f]


def load():
    if not os.path.isdir(DATA):
        sys.exit("eval/data/scifact/ not found. See the download command at the top of this file.")
    corpus = read_jsonl("corpus.jsonl")
    queries = {q["_id"]: q["text"] for q in read_jsonl("queries.jsonl")}
    qrels = {}
    with open(os.path.join(DATA, "qrels", "test.tsv")) as f:
        next(f)  # header
        for line in f:
            qid, doc_id, score = line.split()
            if int(score) > 0:
                qrels.setdefault(qid, set()).add(doc_id)
    return corpus, queries, qrels


def chunk_count():
    with connect() as conn:
        return conn.execute("SELECT count(*) FROM chunks WHERE collection = %s", (COLLECTION,)).fetchone()[0]


def evaluate(mode, queries, qrels):
    rows = []
    for qid, relevant in qrels.items():
        timer = Timer()
        chunks = retrieve(queries[qid], CHUNKS_FETCHED, timer, mode=mode, collection=COLLECTION)
        ranked = list(dict.fromkeys(c["file"].removesuffix(".txt") for c in chunks))[:TOP]  # distinct abstracts
        first = next((i + 1 for i, d in enumerate(ranked) if d in relevant), None)
        rows.append({
            "id": qid,
            "ndcg@10": ndcg(ranked, relevant, TOP),
            "recall@10": len(relevant & set(ranked)) / len(relevant),
            "mrr@10": 1 / first if first else 0.0,
            "hit@1": 1.0 if first == 1 else 0.0,
            "ms": timer.ms["embed"] + timer.ms["search"],
        })
    summary = {m: round(statistics.mean(r[m] for r in rows), 4) for m in ("ndcg@10", "recall@10", "mrr@10", "hit@1")}
    summary["latency_ms_mean"] = round(statistics.mean(r["ms"] for r in rows), 1)
    summary["latency_ms_p95"] = sorted(r["ms"] for r in rows)[int(len(rows) * 0.95)]
    return summary, rows


def main():
    if "delete" in sys.argv[1:]:
        return delete_collection(COLLECTION)
    corpus, queries, qrels = load()
    if "ingest" in sys.argv[1:]:
        docs = ((f"{d['_id']}.txt", f"{d['title']}\n\n{d['text']}".strip().encode("utf-8")) for d in corpus)
        ingest(docs, COLLECTION, "no Gemini, ~2 minutes", poll=10)
        print(f"{chunk_count()} chunks")
        return

    counts = status_counts(COLLECTION)
    if counts.get("done", 0) < len(corpus):
        sys.exit(f"collection {COLLECTION} has {counts.get('done', 0)}/{len(corpus)} abstracts ingested "
                 f"(failed: {counts.get('failed', 0)}). Run: python eval/run_beir.py ingest")

    embed(["warm up"])
    results = {}
    for mode in modes():
        summary, rows = evaluate(mode, queries, qrels)
        results[mode] = {"summary": summary, "queries": rows}
        print(f"{mode:7} nDCG@10 {summary['ndcg@10']:.3f}  recall@10 {summary['recall@10']:.3f}  "
              f"MRR@10 {summary['mrr@10']:.3f}  hit@1 {summary['hit@1']:.3f}  "
              f"latency {summary['latency_ms_mean']} ms (p95 {summary['latency_ms_p95']} ms)")

    chunks = chunk_count()
    config = {"dataset": "BEIR SciFact (test split)", "documents": len(corpus), "queries": len(qrels),
              "chunks": chunks, "chunking": CHUNKING, "chunk_words": CHUNK_WORDS, "chunk_overlap": CHUNK_OVERLAP,
              "chunks_fetched": CHUNKS_FETCHED, "embedding_model": "all-MiniLM-L6-v2"}
    print(f"{len(qrels)} claims, {len(corpus)} abstracts, {chunks} chunks")
    save("beir", config, results)


if __name__ == "__main__":
    main()
