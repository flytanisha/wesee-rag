"""Retrieval quality per mode on eval/questions.yaml.

Ground truth: a chunk is relevant to a question if it contains one of the question's source quotes
(layout-insensitive match, same document). Metrics per mode:
  hit@k      - at least one source passage retrieved in the top k
  recall@k   - share of a question's source passages retrieved (matters for multi-source questions)
  mrr        - 1 / rank of the first relevant chunk (0 if none in top k)
  precision@k - share of the top k chunks that are relevant

Usage:
  uv run python eval/retrieval_eval.py                      # all modes, k=6
  uv run python eval/retrieval_eval.py --k 3 --modes hybrid hybrid+rerank
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from app.retrieve.retriever import retrieve  # noqa: E402
from app.storage.s3 import doc_id_from_key  # noqa: E402
from app.store import milvus  # noqa: E402
from app.textmatch import contains  # noqa: E402

QFILE = Path(__file__).parent / "questions.yaml"


def load_questions() -> list[dict]:
    return yaml.safe_load(QFILE.read_text(encoding="utf-8"))["questions"]


def all_chunks() -> list[dict]:
    return milvus.client().query(milvus.collection(), filter="chunk_index >= 0",
                                 output_fields=["chunk_id", "doc_id", "text"], limit=16384)


def relevant_map(questions: list[dict], chunks: list[dict]) -> dict[str, list[set[str]]]:
    """question id -> list (one per source) of chunk ids containing that source's quote."""
    by_doc: dict[str, list[dict]] = {}
    for c in chunks:
        by_doc.setdefault(c["doc_id"], []).append(c)
    out = {}
    for q in questions:
        groups = []
        for s in q.get("sources", []):
            doc_id = doc_id_from_key(s["doc"])
            groups.append({c["chunk_id"] for c in by_doc.get(doc_id, []) if contains(c["text"], s["quote"])})
        out[q["id"]] = groups
    return out


def retrieval_query(q: dict) -> str:
    """Follow-ups: without the chat rewriter, prepend the previous user turn (baseline)."""
    if q["type"] == "follow_up":
        prev = [t["content"] for t in q.get("history", []) if t["role"] == "user"]
        return " ".join(prev[-1:] + [q["question"]])
    return q["question"]


def evaluate(mode_spec: str, questions: list[dict], rel: dict, k: int) -> tuple[dict, list[dict]]:
    mode, _, rr = mode_spec.partition("+")
    rows = []
    for q in questions:
        groups = rel[q["id"]]
        r = retrieve(retrieval_query(q), mode=mode, top_k=k, use_rerank=(rr == "rerank"))
        ids = [h["chunk_id"] for h in r.chunks]
        relevant_any = set().union(*groups) if groups else set()
        found = [any(i in g for i in ids) for g in groups]
        first = next((i + 1 for i, cid in enumerate(ids) if cid in relevant_any), None)
        rows.append({
            "id": q["id"], "type": q["type"], "hit": any(found),
            "recall": sum(found) / len(found) if found else 0.0,
            "mrr": 1 / first if first else 0.0,
            "precision": sum(cid in relevant_any for cid in ids) / k,
            "retrieved": ids, "relevant": sorted(relevant_any),
        })
    n = len(rows)
    summary = {m: round(sum(r[m] for r in rows) / n, 3) for m in ("hit", "recall", "mrr", "precision")}
    return summary, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--modes", nargs="+", default=["dense", "sparse", "hybrid", "hybrid+rerank"])
    a = ap.parse_args()

    questions = [q for q in load_questions() if q["type"] != "unanswerable"]
    rel = relevant_map(questions, all_chunks())
    empty = [qid for qid, g in rel.items() if not g or not all(g)]
    if empty:
        print("warning: no chunk matches a source quote for:", empty)

    results, details = {}, {}
    for m in a.modes:
        summary, rows = evaluate(m, questions, rel, a.k)
        results[m], details[m] = summary, rows
        misses = [r["id"] for r in rows if not r["hit"]]
        print(f"{m:15} hit@{a.k}={summary['hit']:.3f}  recall@{a.k}={summary['recall']:.3f}  "
              f"MRR={summary['mrr']:.3f}  precision@{a.k}={summary['precision']:.3f}  misses={misses}")

    # per question-type breakdown of recall
    types = sorted({q["type"] for q in questions})
    print(f"\nrecall@{a.k} by question type:")
    print(f"{'type':15}" + "".join(f"{m:>16}" for m in a.modes))
    for t in types:
        line = f"{t:15}"
        for m in a.modes:
            rs = [r["recall"] for r in details[m] if r["type"] == t]
            line += f"{sum(rs) / len(rs):>16.3f}"
        print(line + f"   (n={sum(q['type'] == t for q in questions)})")

    Path("reports").mkdir(exist_ok=True)
    out = Path("reports") / f"retrieval-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps({"k": a.k, "summary": results, "details": details}, indent=2))
    print(f"\nreport: {out}")


if __name__ == "__main__":
    main()
