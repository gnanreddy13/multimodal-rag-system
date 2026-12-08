# Retrieval evaluation (no Gemini calls, free to run any number of times).
#   .venv/bin/python eval/run_eval.py              -> table + summary, saved to eval/results/
#   .venv/bin/python eval/run_eval.py --no-save
#   .venv/bin/python eval/run_eval.py --mode vector   (default: SEARCH_MODE from .env, hybrid)
#
# For each question we search the top 10 chunks and find the rank of the first chunk that
# comes from an expected file. Metrics over the answerable questions:
#   hit@1 / hit@3 / hit@5 : share of questions with a right file at rank <= 1 / 3 / 5
#                           (the app sends the top 5 chunks to Gemini, so hit@5 = "answer was available")
#   MRR                   : mean of 1/rank (0 if not in the top 10), rewards ranking it higher
# Off-topic questions have no right file; we record how close their best match still is,
# which shows whether a distance cutoff could tell them apart.
# Relevance check (query.is_relevant, decides whether Gemini is called at all): share of off-topic
# questions correctly refused, share of answerable questions wrongly refused, at the configured cutoff
# and for a sweep of other cutoffs.
# Follow-ups (eval/followups.json): questions like "what color is it?" after an earlier question,
# searched without and with the previous question as context (rank of the right file, hit@1/hit@5).
import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common import CHUNKING, CHUNK_OVERLAP, CHUNK_WORDS, RELEVANCE_CUTOFF, SEARCH_MODE, Timer, embed  # noqa: E402
from query import is_relevant, retrieve, search  # noqa: E402
from store import connect  # noqa: E402

SEARCH_K = 10
MODE = sys.argv[sys.argv.index("--mode") + 1] if "--mode" in sys.argv else SEARCH_MODE
if MODE not in ("vector", "hybrid"):
    sys.exit("--mode must be vector or hybrid")

with open(os.path.join(ROOT, "eval", "questions.json")) as f:
    questions = json.load(f)["questions"]
with open(os.path.join(ROOT, "eval", "followups.json")) as f:
    followups = json.load(f)["questions"]

with connect() as conn:
    ingested = {r[0] for r in conn.execute("SELECT filename FROM files WHERE status = 'done'")}
needed = {e for q in questions + followups for e in q["expected"]}
missing = needed - ingested
if missing:
    print("These eval files are not ingested yet:", ", ".join(sorted(missing)))
    print("Upload them first, e.g.: python upload.py " + " ".join(f"samples/{m}" for m in sorted(missing)))
    sys.exit(1)

embed(["warm up"])  # load the model before timing anything

rows = []
for q in questions:
    timer = Timer()
    result = search(q["question"], SEARCH_K, timer, MODE)
    results = result["sources"]
    rank = next((i + 1 for i, r in enumerate(results) if r["file"] in q["expected"]), None)
    page = results[rank - 1]["page"] if rank else None  # page of the best chunk from the right file
    rows.append(
        {
            **q,
            "rank": rank,
            "found_page": page,
            "page_ok": (page in q["pages"]) if q.get("pages") else None,
            # what Gemini actually sees: is a chunk from the right page among the top 5?
            "page_in_top5": (
                any(r["file"] in q["expected"] and r["page"] in q["pages"] for r in results[:5])
                if q.get("pages") else None
            ),
            "top_file": results[0]["file"] if results else None,
            "top_dist": round(results[0]["dist"], 3) if results else None,
            # closest chunk among the top 5 (what is_relevant looks at in the app)
            "best_dist": round(min(r["dist"] for r in results[:5]), 3) if results else None,
            "keyword_match": result["keyword_match"],
            "relevant": is_relevant({**result, "sources": results[:5], "closest": None}),  # top 5, as in the app
            "embed_ms": timer.ms["embed"],
            "search_ms": timer.ms["search"],
        }
    )

answerable = [r for r in rows if r["expected"]]
offtopic = [r for r in rows if not r["expected"]]


def hit(rs, k):
    return sum(1 for r in rs if r["rank"] and r["rank"] <= k) / len(rs) if rs else 0.0


def mrr(rs):
    return sum(1 / r["rank"] for r in rs if r["rank"]) / len(rs) if rs else 0.0


# ---- per-question table
print(f"{'id':4} {'rank':>4} {'dist':>6}  {'top result':24} question")
for r in rows:
    if r["expected"]:
        mark = "ok " if r["rank"] == 1 else ("~  " if r["rank"] and r["rank"] <= 5 else "MISS")
        rank = str(r["rank"] or "-")
    else:
        mark, rank = "off", "-"
    page = ""
    if r.get("pages"):
        page = f"  [page {r['found_page']}, expected {'/'.join(map(str, r['pages']))}]"
    if r["expected"] and not r["relevant"]:
        mark = "REFUSED"
    elif not r["expected"] and r["relevant"]:
        mark = "off PASSED"
    print(f"{r['id']:4} {rank:>4} {r['top_dist']:>6}  {r['top_file'][:24]:24} {mark} {r['question']}{page}")

# ---- summary
summary = {
    "questions": len(answerable),
    "hit@1": round(hit(answerable, 1), 3),
    "hit@3": round(hit(answerable, 3), 3),
    "hit@5": round(hit(answerable, 5), 3),
    "mrr": round(mrr(answerable), 3),
    "by_type": {
        t: {"n": len(rs), "hit@1": round(hit(rs, 1), 3), "hit@5": round(hit(rs, 5), 3), "mrr": round(mrr(rs), 3)}
        for t in dict.fromkeys(r["type"] for r in answerable)
        for rs in [[r for r in answerable if r["type"] == t]]
    },
    "pdf_page_accuracy": (
        round(sum(1 for r in paged if r["page_ok"]) / len(paged), 3) if (paged := [r for r in answerable if r.get("pages")]) else None
    ),
    "pdf_page_in_top5": round(sum(1 for r in paged if r["page_in_top5"]) / len(paged), 3) if paged else None,
    "top_dist_answerable_max": max(r["top_dist"] for r in answerable),
    "top_dist_answerable_mean": round(statistics.mean(r["top_dist"] for r in answerable), 3),
    "top_dist_offtopic_min": min(r["top_dist"] for r in offtopic) if offtopic else None,
    "best_dist_answerable_max": max(r["best_dist"] for r in answerable),
    "best_dist_offtopic_min": min(r["best_dist"] for r in offtopic) if offtopic else None,
    "relevance": {
        "cutoff": RELEVANCE_CUTOFF,
        "offtopic_refused": round(sum(1 for r in offtopic if not r["relevant"]) / len(offtopic), 3) if offtopic else None,
        "answerable_refused": round(sum(1 for r in answerable if not r["relevant"]) / len(answerable), 3),
        "answerable_refused_ids": [r["id"] for r in answerable if not r["relevant"]],
        "offtopic_passed_ids": [r["id"] for r in offtopic if r["relevant"]],
    },
    # same check for other cutoffs (keyword match still counts as relevant)
    "cutoff_sweep": {
        str(c): {
            "offtopic_refused": sum(1 for r in offtopic if not (r["best_dist"] <= c or r["keyword_match"])),
            "answerable_refused": sum(1 for r in answerable if not (r["best_dist"] <= c or r["keyword_match"])),
        }
        for c in (0.65, 0.70, 0.72, 0.75, 0.78, 0.80, 0.85)
    },
    "embed_ms_mean": round(statistics.mean(r["embed_ms"] for r in rows), 1),
    "search_ms_mean": round(statistics.mean(r["search_ms"] for r in rows), 1),
}
# ---- follow-up questions: without vs with the previous question as context
def first_rank(results, expected):
    return next((i + 1 for i, r in enumerate(results) if r["file"] in expected), None)


follow_rows = []
for q in followups:
    alone = first_rank(retrieve(q["question"], SEARCH_K, mode=MODE), q["expected"])
    with_ctx = first_rank(retrieve(q["question"], SEARCH_K, mode=MODE, context=q["previous"]), q["expected"])
    follow_rows.append({**q, "rank_alone": alone, "rank_with_context": with_ctx})


def hit_at(rs, key, k):
    return round(sum(1 for r in rs if r[key] and r[key] <= k) / len(rs), 3) if rs else None


summary["followups"] = {
    t: {
        "n": len(rs),
        "alone": {"hit@1": hit_at(rs, "rank_alone", 1), "hit@5": hit_at(rs, "rank_alone", 5)},
        "with_context": {"hit@1": hit_at(rs, "rank_with_context", 1), "hit@5": hit_at(rs, "rank_with_context", 5)},
    }
    for t in ("follow-up", "switch")
    for rs in [[r for r in follow_rows if r["type"] == t]]
}

config = {"mode": MODE, "relevance_cutoff": RELEVANCE_CUTOFF, "chunking": CHUNKING, "chunk_words": CHUNK_WORDS, "chunk_overlap": CHUNK_OVERLAP, "search_k": SEARCH_K,
          "embedding_model": "all-MiniLM-L6-v2", "files_in_index": sorted(ingested)}

print()
print(f"answerable questions: {summary['questions']}")
print(f"hit@1 {summary['hit@1']:.0%}   hit@3 {summary['hit@3']:.0%}   hit@5 {summary['hit@5']:.0%}   MRR {summary['mrr']:.2f}")
for t, s in summary["by_type"].items():
    print(f"  {t:10}: n={s['n']:2}  hit@1 {s['hit@1']:.0%}  hit@5 {s['hit@5']:.0%}  MRR {s['mrr']:.2f}")
if summary["pdf_page_accuracy"] is not None:
    print(f"PDF questions where the best chunk from the right file is on the right page: {summary['pdf_page_accuracy']:.0%}")
    print(f"PDF questions with a chunk from the right page in the top 5 (sent to Gemini): {summary['pdf_page_in_top5']:.0%}")
print(
    f"best-match distance: answerable mean {summary['top_dist_answerable_mean']}, "
    f"worst {summary['top_dist_answerable_max']}; off-topic closest {summary['top_dist_offtopic_min']}"
)
rel = summary["relevance"]
print(
    f"relevance check at cutoff {rel['cutoff']}: off-topic refused {rel['offtopic_refused']:.0%} "
    f"(passed: {', '.join(rel['offtopic_passed_ids']) or 'none'}), answerable wrongly refused "
    f"{rel['answerable_refused']:.0%} ({', '.join(rel['answerable_refused_ids']) or 'none'})"
)
print("cutoff sweep (off-topic refused / answerable wrongly refused): " + "  ".join(
    f"{c}: {v['offtopic_refused']}/{len(offtopic)} {v['answerable_refused']}/{len(answerable)}"
    for c, v in summary["cutoff_sweep"].items()))
print()
print(f"{'id':4} {'alone':>5} {'w/ctx':>5}  question (previous question)")
for r in follow_rows:
    print(f"{r['id']:4} {str(r['rank_alone'] or '-'):>5} {str(r['rank_with_context'] or '-'):>5}  "
          f"{r['question']}  ({r['previous']})")
for t, v in summary["followups"].items():
    print(f"{t:9}: n={v['n']:2}  question alone: hit@1 {v['alone']['hit@1']:.0%} hit@5 {v['alone']['hit@5']:.0%}   "
          f"with previous question: hit@1 {v['with_context']['hit@1']:.0%} hit@5 {v['with_context']['hit@5']:.0%}")
print(f"mode {MODE}, chunking {CHUNKING}")
print(f"latency per question: embed {summary['embed_ms_mean']} ms, search {summary['search_ms_mean']} ms")

if "--no-save" not in sys.argv:
    out_dir = os.path.join(ROOT, "eval", "results")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, time.strftime("%Y%m%d-%H%M%S") + ".json")
    with open(path, "w") as f:
        json.dump({"config": config, "summary": summary, "questions": rows, "followups": follow_rows}, f, indent=2)
    print(f"saved {os.path.relpath(path, ROOT)}")
