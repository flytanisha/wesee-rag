"""Chat orchestration: memory -> rewrite -> retrieve -> answer -> evidence log."""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from app.config import get_settings
from app.generate.answer import generate_answer, rewrite_question
from app.retrieve.retriever import Retrieval, retrieve
from app.store import milvus

EVIDENCE_LOG = Path("logs/evidence.jsonl")
MAX_TURNS = 10  # messages kept per session (5 exchanges)
SUMMARY_CHUNKS = 24  # passages sent for a summary, spread across the document(s)

# "summarise", "overview", "what is this document about", "key points" ... (only used with @-tagged documents)
_SUMMARY = re.compile(
    r"\b(summar(y|ise|ize|ies)|overview|gist|tl;?dr|outline|synopsis|key (points|takeaways|themes)|"
    r"main (points|ideas|topics)|highlights|brief me|what('s| is) (this|the|it) (document |doc |file )?about|"
    r"what does (this|the|it) (document |doc |file )?(cover|say|contain))\b", re.I)


def is_summary_request(question: str) -> bool:
    return bool(_SUMMARY.search(question))


def _spread(chunks: list[dict], n: int) -> list[dict]:
    """n chunks evenly spaced through the document (always keeps the first), in reading order."""
    if len(chunks) <= n:
        return chunks
    step = len(chunks) / n
    return [chunks[int(i * step)] for i in range(n)]


def summary_retrieval(query: str, doc_ids: list[str]) -> Retrieval:
    t = time.perf_counter()
    per_doc = max(6, SUMMARY_CHUNKS // len(doc_ids))
    picked, totals = [], {}
    for d in doc_ids:
        rows = milvus.doc_chunks(d)
        totals[d] = len(rows)
        picked += _spread(rows, per_doc)
    for rank, c in enumerate(picked, start=1):
        c["rank"], c["score"] = rank, None
    expr = "doc_id in [" + ", ".join(f'"{d}"' for d in doc_ids) + "]"
    trace = {"mode": "summary", "top_k": len(picked), "filter": expr, "chunks_in_doc": totals,
             "timings": {"search_ms": round((time.perf_counter() - t) * 1000)}}
    return Retrieval(query=query, mode="summary", rerank=False, chunks=picked, trace=trace)

_sessions: dict[str, list[dict]] = defaultdict(list)
_lock = threading.Lock()


def history(session_id: str) -> list[dict]:
    with _lock:
        return list(_sessions.get(session_id, []))


def reset(session_id: str) -> None:
    with _lock:
        _sessions.pop(session_id, None)


def _remember(session_id: str, question: str, answer: str) -> None:
    with _lock:
        turns = _sessions[session_id]
        turns += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
        del turns[:-MAX_TURNS]


def _log(record: dict) -> None:
    EVIDENCE_LOG.parent.mkdir(exist_ok=True)
    with _lock, EVIDENCE_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def ask(question: str, session_id: str | None = None, mode: str | None = None, top_k: int | None = None,
        rerank: bool | None = None, chat_history: list[dict] | None = None, remember: bool = True,
        doc_ids: list[str] | None = None) -> dict:
    """Answer one chat message. `chat_history` overrides the stored session history (used by evaluation).

    doc_ids: answer only from these documents (the @ mentions in the chat). A summary request about them
    reads passages from across each whole document instead of the top search hits.
    """
    s = get_settings()
    t0 = time.perf_counter()
    session_id = session_id or uuid.uuid4().hex
    hist = chat_history if chat_history is not None else history(session_id)

    t = time.perf_counter()
    standalone = rewrite_question(question, hist)
    rewrite_ms = round((time.perf_counter() - t) * 1000) if hist else 0

    doc_ids = list(dict.fromkeys(doc_ids or []))  # de-duplicated, order kept
    summary = bool(doc_ids) and is_summary_request(question)
    if summary:
        r = summary_retrieval(standalone, doc_ids)
    else:
        r = retrieve(standalone, mode=mode, top_k=top_k, use_rerank=rerank, doc_ids=doc_ids or None)
    ans = generate_answer(standalone, r.chunks, summary=summary)
    if remember and chat_history is None:
        _remember(session_id, question, ans.text)

    timings = {"rewrite_ms": rewrite_ms, **r.trace.get("timings", {}), **ans.timings,
               "total_ms": round((time.perf_counter() - t0) * 1000)}
    result = {
        "request_id": uuid.uuid4().hex,
        "session_id": session_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "question": question,
        "standalone_question": standalone,
        "answer": ans.text,
        "answered": ans.answered,
        "citations": ans.citations,
        "validation": {"invalid_citations": ans.invalid_citations, "uncited_sentences": ans.uncited_sentences},
        "retrieval": {
            "mode": r.mode, "rerank": r.rerank, "top_k": r.trace.get("top_k"), "filter": r.trace.get("filter"),
            "embedding_model": s.embed_model_id, "llm": s.watsonx_model_id,
            "chunks": [{k: c.get(k) for k in ("rank", "chunk_id", "doc_id", "title", "page_start", "page_end",
                                              "section", "score", "dense_rank", "dense_score", "sparse_rank",
                                              "sparse_score", "fused_rank", "fused_score")}
                       for c in r.chunks],
        },
        "timings": timings,
    }
    _log({**result, "raw_answer": ans.raw, "citations": [{k: v for k, v in c.items() if k != "text"}
                                                          for c in ans.citations]})
    return result
