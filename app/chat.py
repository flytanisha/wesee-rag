"""Chat orchestration: memory -> rewrite -> retrieve -> answer -> evidence log."""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from app.config import get_settings
from app.generate.answer import generate_answer, rewrite_question
from app.retrieve.retriever import retrieve

EVIDENCE_LOG = Path("logs/evidence.jsonl")
MAX_TURNS = 10  # messages kept per session (5 exchanges)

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
        rerank: bool | None = None, chat_history: list[dict] | None = None, remember: bool = True) -> dict:
    """Answer one chat message. `chat_history` overrides the stored session history (used by evaluation)."""
    s = get_settings()
    t0 = time.perf_counter()
    session_id = session_id or uuid.uuid4().hex
    hist = chat_history if chat_history is not None else history(session_id)

    t = time.perf_counter()
    standalone = rewrite_question(question, hist)
    rewrite_ms = round((time.perf_counter() - t) * 1000) if hist else 0

    r = retrieve(standalone, mode=mode, top_k=top_k, use_rerank=rerank)
    ans = generate_answer(standalone, r.chunks)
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
