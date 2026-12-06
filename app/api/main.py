"""FastAPI service.

Run:  uv run uvicorn app.api.main:app --host 0.0.0.0 --port 8000
Docs: http://localhost:8000/docs
"""

from __future__ import annotations

import io
import logging
import secrets
import threading
import zipfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from app import chat
from app.api.schemas import (ChatRequest, ChatResponse, ChunkResponse, DocumentInfo, IngestRequest,
                             IngestStatus)
from app.config import get_settings
from app.ingest import jobs
from app.storage import s3
from app.storage.preview import docx_blocks
from app.store import milvus

log = logging.getLogger("wesee.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

_ingest = {"running": False, "last_report": None, "error": None}
_ingest_lock = threading.Lock()


@asynccontextmanager
async def lifespan(_: FastAPI):
    # load the embedding model once at startup so the first question is not slow
    from app.embed.embedder import get_embedder
    t = time.perf_counter()
    emb = get_embedder()
    emb.embed_query("warm up")
    log.info("embedding model ready in %.1fs", time.perf_counter() - t)
    # create the collection (named by MILVUS_COLLECTION) on whatever Milvus .env points to, if it is missing
    try:
        created = not milvus.exists()
        milvus.ensure_collection(emb.dim)
        log.info("milvus collection '%s' %s", milvus.collection(), "created" if created else "found")
    except Exception as e:  # keep the API up so the error is visible in responses, not a crash loop
        log.error("could not prepare milvus collection: %s: %s", type(e).__name__, e)
    yield


app = FastAPI(
    title="WESEE Document Chatbot",
    version="0.1.0",
    description="RAG over watsonx.data documents: EmbeddingGemma 2 + Milvus hybrid search + "
                "Llama 3.3 70B on watsonx.ai, with validated citations and a retrieval trace.",
    lifespan=lifespan,
)

# lets the embeddable React widget (web/) call the API from another origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in get_settings().cors_origins.split(",") if o.strip()],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "X-Admin-Token"],
)


@app.middleware("http")
async def access_log(request: Request, call_next):
    t = time.perf_counter()
    response = await call_next(request)
    log.info("%s %s -> %s in %dms", request.method, request.url.path, response.status_code,
             (time.perf_counter() - t) * 1000)
    return response


@app.post("/chat", response_model=ChatResponse, tags=["chat"])
async def post_chat(req: ChatRequest):
    """Ask a question. Pass the returned session_id back to continue the conversation."""
    try:
        return await run_in_threadpool(chat.ask, req.message, req.session_id, req.mode, req.top_k, req.rerank,
                                     doc_ids=req.doc_ids)
    except Exception as e:
        log.exception("chat failed")
        raise HTTPException(502, f"answer generation failed: {type(e).__name__}: {e}") from e


@app.delete("/chat/{session_id}", tags=["chat"])
def delete_session(session_id: str):
    """Forget a conversation."""
    chat.reset(session_id)
    return {"session_id": session_id, "cleared": True}


@app.get("/chat/{session_id}/history", tags=["chat"])
def get_history(session_id: str):
    return {"session_id": session_id, "messages": chat.history(session_id)}


@app.get("/chunks", response_model=ChunkResponse, tags=["sources"])
def get_chunk(chunk_id: str = Query(..., examples=["navy-cadet-handbook#0059"])):
    """Full source passage for a citation (chunk ids contain '#', so they are passed as a query parameter)."""
    rows = milvus.get_chunks([chunk_id])
    if not rows:
        raise HTTPException(404, f"chunk not found: {chunk_id}")
    return rows[0]


@app.get("/documents", response_model=list[DocumentInfo], tags=["sources"])
def list_documents():
    """Documents currently indexed."""
    return milvus.list_documents()


@app.get("/documents/{doc_id}/link", tags=["sources"])
def document_link(doc_id: str, expires: int = Query(900, ge=60, le=86400)):
    """Temporary download link to the original file in the bucket."""
    url = s3.client().generate_presigned_url(
        "get_object", Params={"Bucket": get_settings().s3_bucket, "Key": _stored(doc_id).key}, ExpiresIn=expires)
    return {"doc_id": doc_id, "url": url, "expires_in": expires}


MEDIA_TYPES = {".pdf": "application/pdf", ".txt": "text/plain; charset=utf-8",
               ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"}


def _stored(doc_id: str) -> s3.StoredDoc:
    docs = {d.doc_id: d for d in s3.list_documents()}
    if doc_id not in docs:
        raise HTTPException(404, f"document not found: {doc_id}")
    return docs[doc_id]


@app.get("/documents/{doc_id}/file", tags=["sources"])
def document_file(doc_id: str, download: bool = False):
    """The original file, streamed from the bucket. Shown in the browser unless download=true."""
    doc = _stored(doc_id)
    obj = s3.client().get_object(Bucket=get_settings().s3_bucket, Key=doc.key)
    disposition = "attachment" if download else "inline"
    safe_name = doc.filename.replace('"', "")
    return StreamingResponse(
        obj["Body"].iter_chunks(1 << 16),
        media_type=MEDIA_TYPES.get(doc.ext, "application/octet-stream"),
        headers={"Content-Disposition": f'{disposition}; filename="{safe_name}"',
                 "Content-Length": str(obj["ContentLength"])},
    )


@app.get("/documents/{doc_id}/preview", tags=["sources"])
def document_preview(doc_id: str):
    """Readable content for the page viewer: text for .txt, structured blocks for .docx (PDFs use /file)."""
    doc = _stored(doc_id)
    if doc.ext == ".pdf":
        return {"doc_id": doc_id, "kind": "pdf"}
    data = s3.client().get_object(Bucket=get_settings().s3_bucket, Key=doc.key)["Body"].read()
    if doc.ext == ".txt":
        return {"doc_id": doc_id, "kind": "text", "text": data.decode("utf-8", errors="replace")}
    return {"doc_id": doc_id, "kind": "docx", "blocks": docx_blocks(data)}


# ------------------------------------------------------------------ uploads from the web page
_upload_lock = threading.Lock()


def require_admin(x_admin_token: str | None = Header(None)) -> None:
    """Uploads and deletes need X-Admin-Token when ADMIN_TOKEN is set in .env."""
    expected = get_settings().admin_token.get_secret_value()
    if expected and not secrets.compare_digest((x_admin_token or "").encode(), expected.encode()):
        raise HTTPException(401, "Admin password required or incorrect.")


def _check_content(ext: str, data: bytes) -> None:
    if not data:
        raise HTTPException(400, "The file is empty.")
    if ext == ".pdf" and not data.startswith(b"%PDF"):
        raise HTTPException(400, "This is not a valid PDF file.")
    if ext == ".docx":
        try:
            if "word/document.xml" not in zipfile.ZipFile(io.BytesIO(data)).namelist():
                raise ValueError
        except Exception:
            raise HTTPException(400, "This is not a valid Word (.docx) file. Old .doc files are not supported.")
    if ext == ".txt":
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise HTTPException(400, "Text files must be UTF-8 encoded.")
        if "\x00" in text:
            raise HTTPException(400, "This does not look like a text file.")


@app.get("/uploads", tags=["uploads"])
def upload_status():
    """Upload settings and the status of recent uploads (queued / processing / ready / failed)."""
    s = get_settings()
    return {"requires_token": bool(s.admin_token.get_secret_value()), "max_mb": s.upload_max_mb,
            "types": sorted(s3.SUPPORTED), "jobs": jobs.all_jobs()}


@app.post("/documents", status_code=202, tags=["uploads"], dependencies=[Depends(require_admin)])
def upload_document(file: UploadFile = File(...), title: str | None = Form(None, max_length=300),
                    replace: bool = Form(False)):
    """Add a document: stored in the bucket, then parsed, chunked, embedded and indexed in the background.

    A file whose name maps to an existing document id returns 409 unless replace=true.
    """
    s = get_settings()
    filename = Path((file.filename or "").replace("\\", "/")).name.strip()
    ext = Path(filename).suffix.lower()
    if ext not in s3.SUPPORTED:
        raise HTTPException(400, f"Unsupported file type '{ext or 'none'}'. Upload PDF, DOCX or TXT.")
    doc_id = s3.doc_id_from_key(filename)
    if not doc_id:
        raise HTTPException(400, "The file name needs at least one letter or digit.")
    limit = s.upload_max_mb * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"The file is larger than {s.upload_max_mb} MB.")
    _check_content(ext, data)
    title = (title or "").strip() or None

    with _upload_lock:
        if jobs.is_busy(doc_id):
            raise HTTPException(409, {"code": "busy", "message": "This document is still being processed. Try again shortly."})
        existing = next((d for d in s3.list_documents() if d.doc_id == doc_id), None)
        if existing and not replace:
            raise HTTPException(409, {"code": "exists", "doc_id": doc_id, "existing_file": existing.filename,
                                      "message": f"A document named '{existing.filename}' already exists."})
        key = s3.key_for(filename)
        s3.upload(key, data, MEDIA_TYPES[ext].split(";")[0], title)
        if existing and existing.key != key:  # e.g. report.pdf replaced by report.docx: keep one file per id
            s3.delete(existing.key)
        job = jobs.enqueue(doc_id, filename, title, replaced=bool(existing))
    log.info("uploaded %s (%d bytes) as %s", filename, len(data), doc_id)
    return job


@app.delete("/documents/{doc_id}", tags=["uploads"], dependencies=[Depends(require_admin)])
def delete_document(doc_id: str):
    """Remove a document from the bucket and from the search index."""
    with _upload_lock:
        if jobs.is_busy(doc_id):
            raise HTTPException(409, "This document is still being processed. Try again shortly.")
        stored = next((d for d in s3.list_documents() if d.doc_id == doc_id), None)
        indexed = doc_id in milvus.doc_etags()
        if not stored and not indexed:
            jobs.forget(doc_id)
            raise HTTPException(404, f"document not found: {doc_id}")
        if stored:
            s3.delete(stored.key)
        milvus.delete_doc(doc_id)
        jobs.forget(doc_id)
    log.info("deleted %s", doc_id)
    return {"doc_id": doc_id, "deleted": True}


@app.post("/documents/sync", tags=["uploads"])
def sync_documents():
    """Bring the index in line with the bucket (for files added or removed directly in the bucket).

    New or changed files are indexed in the background, like uploads; files no longer in the bucket are removed
    from the index. A file that already failed to index is not retried until it changes.
    """
    added, updated, removed, skipped = [], [], [], []
    with _upload_lock:
        stored = s3.list_documents()
        indexed = milvus.doc_etags()
        for doc in stored:
            if indexed.get(doc.doc_id) == doc.etag or jobs.is_busy(doc.doc_id):
                continue
            prev = jobs.get(doc.doc_id)
            if prev and prev.get("status") == "failed" and prev.get("etag") == doc.etag:
                skipped.append(doc.doc_id)
                continue
            jobs.enqueue(doc.doc_id, doc.filename, None, replaced=doc.doc_id in indexed, etag=doc.etag, source="bucket")
            (updated if doc.doc_id in indexed else added).append(doc.doc_id)
        for doc_id in sorted(set(indexed) - {d.doc_id for d in stored}):
            if jobs.is_busy(doc_id):
                continue
            milvus.delete_doc(doc_id)
            jobs.forget(doc_id)
            removed.append(doc_id)
    if added or updated or removed:
        log.info("sync: added=%s updated=%s removed=%s", added, updated, removed)
    return {"added": added, "updated": updated, "removed": removed, "skipped_failed": skipped}


def _run_ingest(force: bool, doc_ids: list[str] | None) -> None:
    from app.ingest.pipeline import ingest
    try:
        with jobs.WORK_LOCK:  # never at the same time as an upload's ingestion
            _ingest["last_report"] = ingest(force=force, only=doc_ids)
        _ingest["error"] = None
    except Exception as e:
        log.exception("ingest failed")
        _ingest["error"] = f"{type(e).__name__}: {e}"
    finally:
        _ingest["running"] = False


@app.post("/ingest", response_model=IngestStatus, status_code=202, tags=["ingestion"], dependencies=[Depends(require_admin)])
def start_ingest(req: IngestRequest):
    """Start (re)ingestion from the bucket in the background. Poll GET /ingest for the result."""
    with _ingest_lock:
        if _ingest["running"]:
            raise HTTPException(409, "ingestion already running")
        _ingest["running"] = True
    threading.Thread(target=_run_ingest, args=(req.force, req.doc_ids), daemon=True).start()
    return _ingest


@app.get("/ingest", response_model=IngestStatus, tags=["ingestion"])
def ingest_status():
    return _ingest


@app.get("/health", tags=["ops"])
def health():
    """Status of Milvus, the bucket, the embedding model and the watsonx.ai settings."""
    s = get_settings()
    out: dict = {"status": "ok"}
    try:
        out["milvus"] = {"ok": True, "collection": s.milvus_collection, "chunks": milvus.count()}
    except Exception as e:
        out["milvus"] = {"ok": False, "error": str(e)[:200]}
    try:
        s3.client().head_bucket(Bucket=s.s3_bucket)
        out["bucket"] = {"ok": True, "name": s.s3_bucket}
    except Exception as e:
        out["bucket"] = {"ok": False, "error": str(e)[:200]}
    from app.embed.embedder import get_embedder
    e = get_embedder()
    out["embedding"] = {"ok": True, "model": s.embed_model_id, "dim": e.dim, "device": getattr(e, "device", None)}
    out["llm"] = {"model": s.watsonx_model_id, "url": s.watsonx_url,
                  "configured": bool(s.watsonx_apikey.get_secret_value())}
    out["evidence_log"] = str(Path(chat.EVIDENCE_LOG).resolve())
    if not (out["milvus"]["ok"] and out["bucket"]["ok"]):
        out["status"] = "degraded"
    return out
