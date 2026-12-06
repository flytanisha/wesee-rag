"""Milvus (watsonx.data) collection: schema, writes and the raw search calls."""

from __future__ import annotations

from functools import lru_cache

from pymilvus import AnnSearchRequest, DataType, Function, FunctionType, MilvusClient, RRFRanker, WeightedRanker

from app.config import get_settings

TEXT_MAX = 16384
OUTPUT_FIELDS = ["chunk_id", "doc_id", "title", "source_path", "doc_type", "section",
                 "page_start", "page_end", "char_start", "char_end", "text"]


@lru_cache
def client() -> MilvusClient:
    s = get_settings()
    kwargs = {}
    if s.milvus_server_pem_path:
        kwargs["server_pem_path"] = s.milvus_server_pem_path
    if s.milvus_server_name:
        kwargs["server_name"] = s.milvus_server_name
    return MilvusClient(uri=s.milvus_grpc_uri, token=s.milvus_token, timeout=60, **kwargs)


def collection() -> str:
    return get_settings().milvus_collection


def ensure_collection(dim: int, drop: bool = False) -> None:
    c, name = client(), collection()
    if drop and c.has_collection(name):
        c.drop_collection(name)
    if c.has_collection(name):
        return
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=128)
    schema.add_field("doc_id", DataType.VARCHAR, max_length=128)
    schema.add_field("etag", DataType.VARCHAR, max_length=64)
    schema.add_field("chunk_index", DataType.INT64)
    schema.add_field("title", DataType.VARCHAR, max_length=512)
    schema.add_field("source_path", DataType.VARCHAR, max_length=1024)
    schema.add_field("doc_type", DataType.VARCHAR, max_length=16)
    schema.add_field("section", DataType.VARCHAR, max_length=1024)
    schema.add_field("page_start", DataType.INT64)
    schema.add_field("page_end", DataType.INT64)
    schema.add_field("char_start", DataType.INT64)
    schema.add_field("char_end", DataType.INT64)
    # English analyzer (tokenise, lower-case, stop words, stemming) feeds the BM25 function.
    schema.add_field("text", DataType.VARCHAR, max_length=TEXT_MAX, enable_analyzer=True,
                     analyzer_params={"type": "english"})
    schema.add_field("dense", DataType.FLOAT_VECTOR, dim=dim)
    schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_function(Function(name="text_bm25", function_type=FunctionType.BM25,
                                 input_field_names=["text"], output_field_names=["sparse"]))

    idx = c.prepare_index_params()
    idx.add_index("dense", index_type="HNSW", metric_type="COSINE", params={"M": 16, "efConstruction": 200})
    idx.add_index("sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25",
                  params={"bm25_k1": 1.2, "bm25_b": 0.75})
    idx.add_index("doc_id", index_type="INVERTED")
    c.create_collection(name, schema=schema, index_params=idx)


def exists() -> bool:
    return client().has_collection(collection())


def doc_etags() -> dict[str, str]:
    """doc_id -> etag of what is currently indexed (reads chunk 0 of each document)."""
    if not exists():  # fresh Milvus: nothing indexed yet
        return {}
    rows = client().query(collection(), filter="chunk_index == 0", output_fields=["doc_id", "etag"], limit=10000,
                          consistency_level="Strong")  # must see uploads / deletes that just happened
    return {r["doc_id"]: r["etag"] for r in rows}


def delete_doc(doc_id: str) -> None:
    client().delete(collection(), filter=f'doc_id == "{doc_id}"')


def insert(rows: list[dict], batch: int = 64) -> None:
    c = client()
    for i in range(0, len(rows), batch):
        c.insert(collection(), rows[i:i + batch])
    c.flush(collection())


def count() -> int:
    return client().query(collection(), filter="", output_fields=["count(*)"])[0]["count(*)"]


def get_chunks(chunk_ids: list[str]) -> list[dict]:
    if not chunk_ids:
        return []
    ids = ", ".join(f'"{i}"' for i in chunk_ids)
    return client().query(collection(), filter=f"chunk_id in [{ids}]", output_fields=OUTPUT_FIELDS)


def doc_chunks(doc_id: str) -> list[dict]:
    """Every chunk of one document, in reading order (for summaries)."""
    rows = client().query(collection(), filter=f'doc_id == "{doc_id}"', output_fields=OUTPUT_FIELDS + ["chunk_index"],
                          limit=16384)
    return sorted(rows, key=lambda r: r["chunk_index"])


def list_documents() -> list[dict]:
    if not exists():  # fresh Milvus: show an empty library instead of failing
        return []
    rows = client().query(collection(), filter="chunk_index == 0",
                          output_fields=["doc_id", "title", "source_path", "doc_type"], limit=10000,
                          consistency_level="Strong")  # the library must reflect uploads / deletes right away
    return sorted(rows, key=lambda r: r["title"])


# ------------------------------------------------------------------ search
def _hits(res) -> list[dict]:
    out = []
    for rank, h in enumerate(res[0] if res else [], start=1):
        ent = h.get("entity", h)
        out.append({**{k: ent.get(k) for k in OUTPUT_FIELDS}, "score": float(h["distance"]), "rank": rank})
    return out


def search_dense(vec: list[float], limit: int, expr: str = "") -> list[dict]:
    res = client().search(collection(), data=[vec], anns_field="dense", limit=limit, filter=expr,
                          search_params={"metric_type": "COSINE", "params": {"ef": max(64, limit * 2)}},
                          output_fields=OUTPUT_FIELDS)
    return _hits(res)


def search_sparse(query: str, limit: int, expr: str = "") -> list[dict]:
    res = client().search(collection(), data=[query], anns_field="sparse", limit=limit, filter=expr,
                          search_params={"metric_type": "BM25"}, output_fields=OUTPUT_FIELDS)
    return _hits(res)


def search_hybrid(vec: list[float], query: str, limit: int, expr: str = "", fusion: str = "rrf",
                  rrf_k: int = 60, weights: tuple[float, float] = (0.5, 0.5), candidates: int = 50) -> list[dict]:
    reqs = [
        AnnSearchRequest(data=[vec], anns_field="dense", limit=candidates, expr=expr or None,
                         param={"metric_type": "COSINE", "params": {"ef": max(64, candidates * 2)}}),
        AnnSearchRequest(data=[query], anns_field="sparse", limit=candidates, expr=expr or None,
                         param={"metric_type": "BM25"}),
    ]
    ranker = RRFRanker(rrf_k) if fusion == "rrf" else WeightedRanker(*weights)
    res = client().hybrid_search(collection(), reqs=reqs, ranker=ranker, limit=limit, output_fields=OUTPUT_FIELDS)
    return _hits(res)
