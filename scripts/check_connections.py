"""Step 1 check: verify every external piece before building the pipeline.

Usage:
    uv run python scripts/check_connections.py            # all checks
    uv run python scripts/check_connections.py milvus s3  # only some
Checks: config, milvus, milvus_hybrid, milvus_rest, s3, embed, watsonx

Secrets are never printed.
"""

from __future__ import annotations

import socket
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402

S = get_settings()
RESULTS: list[tuple[str, str, str]] = []  # (check, status, detail)
VERBOSE = "-v" in sys.argv


def record(name: str, status: str, detail: str = "") -> None:
    RESULTS.append((name, status, detail))
    icon = {"PASS": "✅", "FAIL": "❌", "WARN": "⚠️ ", "SKIP": "⏭️ "}[status]
    print(f"{icon} {name}: {detail}")


def run(name: str, fn) -> None:
    try:
        fn()
    except Exception as e:  # report and continue with the other checks
        record(name, "FAIL", f"{type(e).__name__}: {e}")
        if VERBOSE:
            traceback.print_exc()


def missing(*fields: str) -> list[str]:
    out = []
    for f in fields:
        v = getattr(S, f)
        v = v.get_secret_value() if hasattr(v, "get_secret_value") else v
        if v in ("", None):
            out.append(f.upper())
    return out


def tcp_open(host: str, port: int, timeout: float = 5.0) -> bool:
    with socket.create_connection((host, port), timeout=timeout):
        return True


# ---------------------------------------------------------------- config
def check_config() -> None:
    groups = {
        "milvus": ("milvus_host", "milvus_grpc_port", "milvus_user", "milvus_password"),
        "s3": ("s3_endpoint", "s3_access_key", "s3_secret_key", "s3_bucket"),
        "watsonx": ("watsonx_url", "watsonx_apikey"),
    }
    if Path(".env").exists():
        record("config", "PASS", "settings from .env (environment variables override it)")
    elif S.milvus_host or S.s3_endpoint or S.watsonx_url:
        record("config", "PASS", "settings from environment variables (e.g. the container's --env-file)")
    else:
        record("config", "WARN", ".env not found - copy .env.example to .env and fill it in")
    for g, fields in groups.items():
        m = missing(*fields)
        if m:
            record(f"config.{g}", "WARN", "missing " + ", ".join(m))
        else:
            record(f"config.{g}", "PASS", "all required values set")
    if not (S.watsonx_project_id or S.watsonx_space_id):
        record("config.watsonx", "WARN", "set WATSONX_PROJECT_ID or WATSONX_SPACE_ID")


# ---------------------------------------------------------------- milvus (gRPC)
def milvus_client():
    from pymilvus import MilvusClient

    kwargs = {}
    if S.milvus_server_pem_path:
        kwargs["server_pem_path"] = S.milvus_server_pem_path
    if S.milvus_server_name:
        kwargs["server_name"] = S.milvus_server_name
    return MilvusClient(uri=S.milvus_grpc_uri, token=S.milvus_token, timeout=20, **kwargs)


def check_milvus() -> None:
    if m := missing("milvus_host", "milvus_grpc_port", "milvus_user", "milvus_password"):
        record("milvus.grpc", "SKIP", "missing " + ", ".join(m))
        return
    tcp_open(S.milvus_host, S.milvus_grpc_port)
    record("milvus.tcp", "PASS", f"{S.milvus_host}:{S.milvus_grpc_port} reachable")
    client = milvus_client()
    version = client.get_server_version()
    cols = client.list_collections()
    record("milvus.grpc", "PASS", f"connected, server {version}, {len(cols)} collection(s): {cols[:10]}")
    try:
        major, minor = (int(x) for x in version.lstrip("v").split(".")[:2])
        if (major, minor) >= (2, 5):
            record("milvus.version", "PASS", f"{version} >= 2.5 (BM25 function should be available)")
        else:
            record("milvus.version", "WARN", f"{version} < 2.5: no built-in BM25, use client-side sparse vectors")
    except ValueError:
        record("milvus.version", "WARN", f"could not parse version '{version}'")


def check_milvus_hybrid() -> None:
    """Create a tiny temporary collection with dense + BM25 sparse, run hybrid search, drop it."""
    if missing("milvus_host", "milvus_grpc_port", "milvus_user", "milvus_password"):
        record("milvus.hybrid", "SKIP", "Milvus config missing")
        return
    from pymilvus import AnnSearchRequest, DataType, Function, FunctionType, MilvusClient, RRFRanker

    client = milvus_client()
    name = "rag_check_tmp"
    if client.has_collection(name):
        client.drop_collection(name)
    try:
        schema = MilvusClient.create_schema(auto_id=False)
        schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=32)
        schema.add_field("text", DataType.VARCHAR, max_length=1000, enable_analyzer=True)
        schema.add_field("dense", DataType.FLOAT_VECTOR, dim=4)
        schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
        schema.add_function(
            Function(name="bm25", function_type=FunctionType.BM25,
                     input_field_names=["text"], output_field_names=["sparse"])
        )
        idx = client.prepare_index_params()
        idx.add_index("dense", index_type="HNSW", metric_type="COSINE", params={"M": 16, "efConstruction": 64})
        idx.add_index("sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
        client.create_collection(name, schema=schema, index_params=idx)

        client.insert(name, [
            {"id": "a", "text": "annual leave policy allows 24 days per year", "dense": [1, 0, 0, 0]},
            {"id": "b", "text": "travel reimbursement requires original receipts", "dense": [0, 1, 0, 0]},
            {"id": "c", "text": "the security badge must be worn at all times", "dense": [0, 0, 1, 0]},
        ])
        client.flush(name)
        time.sleep(1)

        res = client.hybrid_search(
            name,
            reqs=[
                AnnSearchRequest(data=[[0.9, 0.1, 0, 0]], anns_field="dense",
                                 param={"metric_type": "COSINE"}, limit=3),
                AnnSearchRequest(data=["leave days"], anns_field="sparse",
                                 param={"metric_type": "BM25"}, limit=3),
            ],
            ranker=RRFRanker(60),
            limit=3,
            output_fields=["text"],
        )
        top = res[0][0]["id"] if res and res[0] else None
        if top == "a":
            record("milvus.hybrid", "PASS", "BM25 function + dense + RRF hybrid search work (top hit correct)")
        else:
            record("milvus.hybrid", "WARN", f"hybrid search ran but top hit was {top!r}, expected 'a'")
    finally:
        if client.has_collection(name):
            client.drop_collection(name)


# ---------------------------------------------------------------- milvus REST
def check_milvus_rest() -> None:
    if missing("milvus_host", "milvus_rest_port"):
        record("milvus.rest", "SKIP", "MILVUS_REST_PORT not set (optional)")
        return
    import requests

    tcp_open(S.milvus_host, S.milvus_rest_port)
    # On watsonx.data this port is Milvus's HTTP port (internal 9091: health/metrics)
    # behind basic auth. The v2 REST API is not served here; the app uses gRPC, so REST is optional.
    base = S.milvus_rest_base
    verify = S.milvus_server_pem_path or True
    auth = (S.milvus_user, S.milvus_password.get_secret_value())
    r = requests.get(f"{base}/healthz", auth=auth, timeout=10, verify=verify)
    if r.status_code == 200 and r.text.strip() == "OK":
        record("milvus.health", "PASS", "/healthz -> OK")
    else:
        record("milvus.health", "WARN", f"/healthz -> {r.status_code}")

    r = requests.post(f"{base}/v2/vectordb/collections/list", auth=auth, json={}, timeout=10, verify=verify)
    try:
        ok = r.status_code == 200 and r.json().get("code", 1) == 0
    except ValueError:
        ok = False
    record("milvus.rest_v2", "PASS" if ok else "WARN",
           "v2 REST API available" if ok else f"v2 REST API not served on this port ({r.status_code}); "
                                              "not needed, the app uses gRPC")


# ---------------------------------------------------------------- object storage
def check_s3() -> None:
    if m := missing("s3_endpoint", "s3_access_key", "s3_secret_key", "s3_bucket"):
        record("s3", "SKIP", "missing " + ", ".join(m))
        return
    import boto3
    from botocore.config import Config

    s3 = boto3.client(
        "s3",
        endpoint_url=S.s3_endpoint,
        aws_access_key_id=S.s3_access_key.get_secret_value(),
        aws_secret_access_key=S.s3_secret_key.get_secret_value(),
        region_name=S.s3_region,
        verify=S.s3_verify_ssl,
        # S3-compatible (COS / MinIO): path-style URLs (endpoint/bucket/key), not bucket.endpoint
        config=Config(s3={"addressing_style": "path"}, signature_version="s3v4"),
    )
    s3.head_bucket(Bucket=S.s3_bucket)
    resp = s3.list_objects_v2(Bucket=S.s3_bucket, Prefix=S.s3_prefix, MaxKeys=50)
    n = resp.get("KeyCount", 0)
    record("s3.read", "PASS", f"bucket '{S.s3_bucket}' reachable, {n} object(s) under '{S.s3_prefix}'")

    key = f"{S.s3_prefix}_check/write_test.txt"
    s3.put_object(Bucket=S.s3_bucket, Key=key, Body=b"ok")
    s3.delete_object(Bucket=S.s3_bucket, Key=key)
    record("s3.write", "PASS", "write + delete under prefix work")


# ---------------------------------------------------------------- embeddings
def check_embed() -> None:
    import torch
    from sentence_transformers import SentenceTransformer

    device = S.embed_device or ("cuda" if torch.cuda.is_available()
                                else "mps" if torch.backends.mps.is_available() else "cpu")
    t0 = time.time()
    token = S.hf_token.get_secret_value() or None
    # Text-only: skip the vision and audio encoders (740M -> 270M params), per the model card.
    model = SentenceTransformer(
        S.embed_model_id, device=device, token=token,
        config_kwargs={"vision_config": None, "audio_config": None},
    )
    model.max_seq_length = 8192  # model card: 8,192-token context (tokenizer reports no limit)
    load_s = time.time() - t0

    docs = [
        "title: HR Policy | text: Employees are entitled to 24 days of annual leave per calendar year.",
        "title: Finance Policy | text: Travel expenses are reimbursed only with original receipts.",
    ]
    t0 = time.time()
    q = model.encode("How many vacation days do I get?", prompt_name="QuestionAnswering",
                     normalize_embeddings=True)
    d = model.encode(docs, normalize_embeddings=True)  # document prefix applied manually above
    enc_s = time.time() - t0
    sims = (d @ q).tolist()
    dim = q.shape[-1]

    record("embed.load", "PASS", f"{S.embed_model_id} on {device} in {load_s:.1f}s, "
                                 f"max_seq_length={model.max_seq_length}")
    status = "PASS" if dim == S.embed_dim else "WARN"
    record("embed.dim", status, f"dimension {dim} (EMBED_DIM={S.embed_dim})")
    status = "PASS" if sims[0] > sims[1] else "WARN"
    record("embed.sanity", status, f"query vs [leave, travel] similarity = "
                                   f"[{sims[0]:.3f}, {sims[1]:.3f}], encode {enc_s:.2f}s")


# ---------------------------------------------------------------- watsonx.ai
def check_watsonx() -> None:
    if m := missing("watsonx_url", "watsonx_apikey"):
        record("watsonx", "SKIP", "missing " + ", ".join(m))
        return
    if not (S.watsonx_project_id or S.watsonx_space_id):
        record("watsonx", "SKIP", "set WATSONX_PROJECT_ID or WATSONX_SPACE_ID")
        return
    from ibm_watsonx_ai import APIClient, Credentials
    from ibm_watsonx_ai.foundation_models import ModelInference

    cred_kwargs = {"url": S.watsonx_url, "api_key": S.watsonx_apikey.get_secret_value()}
    if S.watsonx_username:  # watsonx.ai software (CPD)
        cred_kwargs.update(username=S.watsonx_username,
                           instance_id=S.watsonx_instance_id or "openshift",
                           version=S.watsonx_version or None,
                           verify=S.watsonx_verify_ssl)
    creds = Credentials(**cred_kwargs)
    scope = {"project_id": S.watsonx_project_id} if S.watsonx_project_id else {"space_id": S.watsonx_space_id}

    client = APIClient(creds, **scope)
    record("watsonx.auth", "PASS", f"authenticated to {S.watsonx_url}")

    # Model availability: LLM + any rerankers / embedding models served
    try:
        specs = client.foundation_models.get_model_specs() or {}
        resources = specs.get("resources", [])
        ids = {r.get("model_id") for r in resources}
        if S.watsonx_model_id in ids:
            record("watsonx.llm_listed", "PASS", f"{S.watsonx_model_id} is in the model list")
        else:
            record("watsonx.llm_listed", "WARN", f"{S.watsonx_model_id} not in the listed models "
                                                 "(may need deploy on demand)")

        def with_fn(fn: str) -> list[str]:
            return sorted(r["model_id"] for r in resources
                          if any(f.get("id") == fn for f in r.get("functions", [])))

        record("watsonx.rerankers", "PASS", f"rerank models served: {with_fn('rerank') or 'none'}")
        if VERBOSE:
            print("   chat models:", with_fn("text_chat"))
            print("   embedding models:", with_fn("embedding"))
    except Exception as e:
        record("watsonx.models", "WARN", f"could not list models: {type(e).__name__}: {e}")

    model = ModelInference(model_id=S.watsonx_model_id, credentials=creds, **scope)
    t0 = time.time()
    resp = model.chat(
        messages=[{"role": "user", "content": "Reply with exactly the word: ready"}],
        params={"max_tokens": 10, "temperature": 0},
    )
    text = resp["choices"][0]["message"]["content"].strip()
    record("watsonx.chat", "PASS", f"{S.watsonx_model_id} replied {text!r} in {time.time() - t0:.1f}s")


# ---------------------------------------------------------------- main
CHECKS = {
    "config": check_config,
    "milvus": check_milvus,
    "milvus_hybrid": check_milvus_hybrid,
    "milvus_rest": check_milvus_rest,
    "s3": check_s3,
    "embed": check_embed,
    "watsonx": check_watsonx,
}


def main() -> int:
    wanted = [a for a in sys.argv[1:] if not a.startswith("-")] or list(CHECKS)
    for name in wanted:
        if name not in CHECKS:
            print(f"unknown check '{name}'. choose from: {', '.join(CHECKS)}")
            return 2
        print(f"\n--- {name} ---")
        run(name, CHECKS[name])

    print("\n================ summary ================")
    for name, status, _ in RESULTS:
        print(f"{status:5} {name}")
    return 1 if any(s == "FAIL" for _, s, _ in RESULTS) else 0


if __name__ == "__main__":
    sys.exit(main())
