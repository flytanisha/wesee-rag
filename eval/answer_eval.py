"""End-to-end evaluation: runs every question through the chatbot and scores the four measures.

  1. Answer correctness        - LLM judge vs ground truth + key facts (unanswerable: must decline)
  2. Relevance of context      - LLM judge marks each retrieved chunk relevant / not; plus ground-truth precision
  3. Citation accuracy and     - citations resolve to a stored passage (traceability), cited passages support
     traceability                the sentence that cites them (LLM judge), answers cite a ground-truth passage
  4. Retrieval quality         - hit@k, recall@k, MRR against the ground-truth passages

The judge is a different watsonx.ai model from the answering model (EVAL_JUDGE_MODEL_ID) to reduce
self-preference bias. LLM judges are still imperfect: a manual review sample is written alongside.

Usage:
  uv run python eval/answer_eval.py                    # default settings (hybrid, k from config)
  uv run python eval/answer_eval.py --mode dense --limit 10
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import chat  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.generate.llm import WatsonxChat  # noqa: E402
from app.store import milvus  # noqa: E402
from eval.retrieval_eval import all_chunks, load_questions, relevant_map  # noqa: E402

REPORTS = Path("reports")

# ------------------------------------------------------------------ judge prompts
CORRECTNESS = """You are grading a chatbot answer against a reference answer.

Question: {question}
Reference answer: {reference}
Key facts a correct answer must contain: {key_facts}
{behaviour}
Chatbot answer:
\"\"\"{answer}\"\"\"

Grade:
- 1   = correct and contains all key facts (extra correct detail is fine)
- 0.5 = partly correct: some key facts missing, or minor errors
- 0   = wrong, contradicts the reference, missing most key facts, or wrongly says it cannot answer
Ignore citation markers like [1]. Reply with JSON only:
{{"score": <1|0.5|0>, "missing": [<key facts missing>], "errors": [<wrong statements>], "reason": "<one sentence>"}}"""

SUPPORT = """For each numbered statement, decide whether the quoted source text supports it.
"yes" = fully supported, "partial" = only partly supported, "no" = not supported or contradicted.
Judge only against the given source text, not your own knowledge.

{items}

Reply with JSON only: {{"results": [{{"i": <number>, "verdict": "yes|partial|no"}}, ...]}}"""

RELEVANCE = """Question: {question}

For each numbered passage, decide if it contains information that helps answer the question.

{passages}

Reply with JSON only: {{"relevant": [<true|false for passage 1>, <passage 2>, ...]}}"""


def _json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON in judge output: {text[:200]}")
    return json.loads(m.group(0))


def judge_call(judge: WatsonxChat, prompt: str, max_tokens: int = 600) -> dict:
    for attempt in range(3):
        try:
            return _json(judge.chat([{"role": "user", "content": prompt}], max_tokens=max_tokens))
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)
    return {}


# ------------------------------------------------------------------ scoring pieces
_ABBREV = re.compile(r"(?:\b[A-Z]\.|\b(?:[A-Z][a-z]{1,4}|No|Nos|Vol|vs|approx|etc)\.)$")


def split_sentences(text: str) -> list[str]:
    """Sentence split that does not break at initials or abbreviations (Brig. K.S. Dhillon, Lt. Gen.)."""
    out = []
    for para in re.split(r"\n+", text):
        start = 0
        for m in re.finditer(r"(?<=[.!?])(?:\s*\[\d+\])*\s+(?=[A-Z\"(])", para):
            head = para[start:m.start()].rstrip()
            if _ABBREV.search(re.sub(r"(?:\s*\[\d+\])+$", "", head)):
                continue
            out.append(para[start:m.end()].strip())
            start = m.end()
        if para[start:].strip():
            out.append(para[start:].strip())
    return out


def cited_statements(answer: str, citations: list[dict]) -> list[tuple[str, list[dict]]]:
    by_n = {c["n"]: c for c in citations}
    out = []
    for sent in split_sentences(answer):
        nums = [int(n) for n in re.findall(r"\[(\d+)\]", sent)]
        if nums:
            clean = re.sub(r"\[\d+\]", "", sent).strip()
            out.append((clean, [by_n[n] for n in nums if n in by_n]))
    return out


def score_question(q: dict, res: dict, rel_groups: list[set[str]], judge: WatsonxChat, k: int) -> dict:
    row: dict = {"id": q["id"], "type": q["type"], "question": q["question"],
                 "standalone_question": res["standalone_question"], "answer": res["answer"],
                 "reference": q["answer"], "answered": res["answered"],
                 "total_ms": res["timings"].get("total_ms")}

    # 1. answer correctness
    if q["type"] == "unanswerable" and not res["answered"]:
        row.update(correctness=1.0, correctness_reason="correctly declined")
    else:
        behaviour = f"Expected behaviour: {q['expected_behaviour']}\n" if q.get("expected_behaviour") else ""
        j = judge_call(judge, CORRECTNESS.format(question=q["question"], reference=q["answer"],
                                                 key_facts=", ".join(q.get("key_facts", [])) or "(none)",
                                                 behaviour=behaviour, answer=res["answer"]))
        row.update(correctness=float(j.get("score", 0)), correctness_reason=j.get("reason", ""),
                   missing=j.get("missing", []), errors=j.get("errors", []))

    # 3. citations: traceability, support, ground-truth hit
    cites = res["citations"]
    resolved = {c["chunk_id"]: c for c in milvus.get_chunks([c["chunk_id"] for c in cites])}
    row["n_citations"] = len(cites)
    row["citations_resolvable"] = sum(
        1 for c in cites if c["chunk_id"] in resolved and resolved[c["chunk_id"]]["text"] == c["text"])
    row["invalid_citations"] = len(res["validation"]["invalid_citations"])
    row["uncited_sentences"] = res["validation"]["uncited_sentences"]
    stmts = cited_statements(res["answer"], cites)
    if stmts:
        items = "\n\n".join(
            f"{i}. Statement: {s}\n   Source text: " + " ... ".join(c["text"][:4000] for c in cs)
            for i, (s, cs) in enumerate(stmts, start=1))
        verdicts = judge_call(judge, SUPPORT.format(items=items), max_tokens=400).get("results", [])
        vmap = {int(v["i"]): v["verdict"] for v in verdicts if "i" in v}
        scores = [{"yes": 1.0, "partial": 0.5}.get(vmap.get(i, "no"), 0.0) for i in range(1, len(stmts) + 1)]
        row["support"] = sum(scores) / len(scores)
        row["unsupported_statements"] = [s for (s, _), sc in zip(stmts, scores) if sc == 0]
    else:
        row["support"] = None
    gt_ids = set().union(*rel_groups) if rel_groups else set()
    row["cites_ground_truth"] = (any(c["chunk_id"] in gt_ids for c in cites)) if gt_ids else None

    # 2. context relevance (LLM judged) + 4. retrieval quality (ground truth)
    retrieved = res["retrieval"]["chunks"]
    texts = {c["chunk_id"]: c["text"] for c in milvus.get_chunks([c["chunk_id"] for c in retrieved])}
    passages = "\n\n".join(f"{i}. {texts.get(c['chunk_id'], '')[:4000]}" for i, c in enumerate(retrieved, start=1))
    flags = judge_call(judge, RELEVANCE.format(question=res["standalone_question"], passages=passages),
                       max_tokens=200).get("relevant", [])
    row["context_relevance"] = (sum(bool(f) for f in flags[:len(retrieved)]) / len(retrieved)) if retrieved else 0.0
    ids = [c["chunk_id"] for c in retrieved]
    if rel_groups:
        found = [any(i in g for i in ids) for g in rel_groups]
        first = next((n + 1 for n, cid in enumerate(ids) if cid in gt_ids), None)
        row.update(hit=any(found), recall=sum(found) / len(found), mrr=1 / first if first else 0.0,
                   gt_precision=sum(cid in gt_ids for cid in ids) / len(ids) if ids else 0.0)
    row["retrieved"] = ids
    row["cited"] = [c["chunk_id"] for c in cites]
    return row


def mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def summarise(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["type"] != "unanswerable"]
    unans = [r for r in rows if r["type"] == "unanswerable"]
    all_cites = sum(r["n_citations"] for r in rows)
    lat = sorted(r["total_ms"] for r in rows if r["total_ms"])
    return {
        "questions": len(rows),
        "answer_correctness": {
            "answerable_mean": mean(r["correctness"] for r in answerable),
            "fully_correct_share": mean(float(r["correctness"] == 1) for r in answerable),
            "unanswerable_handled": mean(r["correctness"] for r in unans),  # declined, or said what is missing
            "by_type": {t: mean(r["correctness"] for r in rows if r["type"] == t)
                        for t in sorted({r["type"] for r in rows})},
        },
        "context_relevance": {
            "llm_judged_relevant_share": mean(r["context_relevance"] for r in answerable),
            "ground_truth_precision": mean(r.get("gt_precision") for r in answerable),
        },
        "citations": {
            "citations_total": all_cites,
            "resolvable_share": round(sum(r["citations_resolvable"] for r in rows) / all_cites, 3) if all_cites else None,
            "answers_without_invalid_citations": mean(float(r["invalid_citations"] == 0) for r in rows),
            "support_share": mean(r["support"] for r in rows),
            "answers_citing_ground_truth": mean(float(r["cites_ground_truth"]) for r in answerable
                                                if r["cites_ground_truth"] is not None),
            "answers_with_uncited_sentences": mean(float(r["uncited_sentences"] > 0) for r in answerable),
        },
        "retrieval": {m: mean(r.get(m) for r in answerable) for m in ("hit", "recall", "mrr")},
        "latency_ms": {"mean": round(statistics.mean(lat)) if lat else None,
                       "p95": lat[max(0, -(-95 * len(lat) // 100) - 1)] if lat else None},  # nearest rank
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    s = get_settings()
    k = a.top_k or s.top_k
    mode = a.mode or s.retrieval_mode

    questions = load_questions()[: a.limit]
    rel = relevant_map(questions, all_chunks())
    judge = WatsonxChat(s.eval_judge_model_id)
    rows = []
    for n, q in enumerate(questions, start=1):
        try:
            res = chat.ask(q["question"], mode=mode, top_k=k, rerank=a.rerank,
                           chat_history=q.get("history", []), remember=False)
            row = score_question(q, res, rel[q["id"]], judge, k)
        except Exception as e:
            row = {"id": q["id"], "type": q["type"], "error": f"{type(e).__name__}: {e}"}
        rows.append(row)
        print(f"[{n}/{len(questions)}] {q['id']} {q['type']:13} correctness={row.get('correctness')} "
              f"support={row.get('support')} relevance={row.get('context_relevance')} "
              f"hit={row.get('hit')} {row.get('error', '')}", flush=True)

    ok = [r for r in rows if "error" not in r]
    summary = summarise(ok)
    summary["errors"] = [r["id"] for r in rows if "error" in r]
    config = {"mode": mode, "top_k": k, "rerank": a.rerank, "embedding_model": s.embed_model_id,
              "llm": s.watsonx_model_id, "judge": s.eval_judge_model_id, "chunk_tokens": s.chunk_tokens,
              "chunk_overlap_tokens": s.chunk_overlap_tokens}

    REPORTS.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = REPORTS / f"answer-eval-{stamp}.json"
    out.write_text(json.dumps({"config": config, "summary": summary, "rows": rows}, indent=2, ensure_ascii=False))

    # manual review sample (LLM judges are imperfect)
    sample = random.Random(7).sample(ok, min(12, len(ok)))
    with open(REPORTS / f"manual-review-{stamp}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "type", "question", "reference", "answer", "judge_score", "judge_reason",
                    "reviewer_score (1/0.5/0)", "reviewer_notes"])
        for r in sample:
            w.writerow([r["id"], r["type"], r["question"], r["reference"], r["answer"],
                        r["correctness"], r.get("correctness_reason", ""), "", ""])

    print("\n" + json.dumps({"config": config, "summary": summary}, indent=2))
    print(f"\nreport: {out}\nmanual review sample: reports/manual-review-{stamp}.csv")


if __name__ == "__main__":
    main()
