"""Retrieval: dense (EmbeddingGemma 2), sparse (Milvus BM25), hybrid (Milvus RRF), optional rerank.

Returns chunks plus a trace with each chunk's rank and score at every stage, so the UI and the
evaluation can show why a chunk was retrieved.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

from app.config import get_settings
from app.embed.embedder import get_embedder
from app.store import milvus

Mode = Literal["dense", "sparse", "hybrid"]


@dataclass
class Retrieval:
    query: str
    mode: str
    rerank: bool
    chunks: list[dict]
    trace: dict = field(default_factory=dict)


@lru_cache
def _reranker():
    from ibm_watsonx_ai.foundation_models import Rerank

    from app.watsonx import credentials, scope
    return Rerank(model_id=get_settings().watsonx_rerank_model_id, credentials=credentials(), **scope())


def rerank(query: str, hits: list[dict], top_k: int) -> list[dict]:
    """Reorder hits with the watsonx.ai rerank model; keeps the pre-rerank rank in the trace."""
    if not hits:
        return hits
    res = _reranker().generate(query=query, inputs=[h["text"] for h in hits],
                               params={"truncate_input_tokens": 512, "return_options": {"top_n": len(hits)}})
    order = sorted(res["results"], key=lambda r: r["score"], reverse=True)
    out = []
    for new_rank, r in enumerate(order[:top_k], start=1):
        h = dict(hits[r["index"]])
        h["fused_rank"], h["fused_score"] = h["rank"], h["score"]
        h["rank"], h["score"] = new_rank, float(r["score"])
        out.append(h)
    return out


def retrieve(query: str, mode: Mode | None = None, top_k: int | None = None, use_rerank: bool | None = None,
             doc_ids: list[str] | None = None) -> Retrieval:
    s = get_settings()
    mode = mode or s.retrieval_mode
    top_k = top_k or s.top_k
    use_rerank = s.rerank if use_rerank is None else use_rerank
    expr = ""
    if doc_ids:
        expr = "doc_id in [" + ", ".join(f'"{d}"' for d in doc_ids) + "]"
    # with reranking, fetch a wider pool and let the reranker pick the top_k
    pool = max(top_k, s.candidates) if use_rerank else top_k
    timings, trace = {}, {"mode": mode, "top_k": top_k, "rerank": use_rerank, "filter": expr or None}

    t = time.perf_counter()
    vec = get_embedder().embed_query(query).tolist() if mode in ("dense", "hybrid") else None
    timings["embed_ms"] = round((time.perf_counter() - t) * 1000)

    t = time.perf_counter()
    if mode == "dense":
        hits = milvus.search_dense(vec, pool, expr)
    elif mode == "sparse":
        hits = milvus.search_sparse(query, pool, expr)
    elif mode == "hybrid":
        hits = milvus.search_hybrid(vec, query, pool, expr, candidates=s.candidates)
        # per-retriever ranks for the trace (shows what each side contributed)
        dense = {h["chunk_id"]: (h["rank"], h["score"]) for h in milvus.search_dense(vec, s.candidates, expr)}
        sparse = {h["chunk_id"]: (h["rank"], h["score"]) for h in milvus.search_sparse(query, s.candidates, expr)}
        for h in hits:
            h["dense_rank"], h["dense_score"] = dense.get(h["chunk_id"], (None, None))
            h["sparse_rank"], h["sparse_score"] = sparse.get(h["chunk_id"], (None, None))
    else:
        raise ValueError(f"unknown mode {mode!r}")
    timings["search_ms"] = round((time.perf_counter() - t) * 1000)

    if use_rerank:
        t = time.perf_counter()
        hits = rerank(query, hits, top_k)
        timings["rerank_ms"] = round((time.perf_counter() - t) * 1000)
    hits = hits[:top_k]
    trace["timings"] = timings
    return Retrieval(query=query, mode=mode, rerank=use_rerank, chunks=hits, trace=trace)
