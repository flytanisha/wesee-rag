"""Background ingestion for documents uploaded through the web page.

All ingestion (uploads and POST /ingest) runs one job at a time under WORK_LOCK, so two runs never write
the same document at once. Job status is kept in memory for the page to poll.
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone

log = logging.getLogger(__name__)

WORK_LOCK = threading.Lock()
_jobs: dict[str, dict] = {}       # doc_id -> latest job
_jobs_lock = threading.Lock()
MAX_JOBS = 100


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _set(doc_id: str, **fields) -> None:
    with _jobs_lock:
        job = _jobs.setdefault(doc_id, {"doc_id": doc_id})
        job.update(fields, updated=_now())
        if len(_jobs) > MAX_JOBS:  # forget the oldest finished jobs
            done = sorted((j for j in _jobs.values() if j["status"] in ("ready", "failed")), key=lambda j: j["updated"])
            for j in done[: len(_jobs) - MAX_JOBS]:
                _jobs.pop(j["doc_id"], None)


def all_jobs() -> list[dict]:
    with _jobs_lock:
        return sorted((dict(j) for j in _jobs.values()), key=lambda j: j["updated"], reverse=True)


def is_busy(doc_id: str) -> bool:
    with _jobs_lock:
        return _jobs.get(doc_id, {}).get("status") in ("queued", "processing")


def forget(doc_id: str) -> None:
    with _jobs_lock:
        _jobs.pop(doc_id, None)


def _run(doc_id: str) -> None:
    from app.ingest.pipeline import ingest
    with WORK_LOCK:
        _set(doc_id, status="processing")
        try:
            report = ingest(force=True, only=[doc_id])
            entry = next((d for d in report["documents"] if d["doc_id"] == doc_id), None)
            if entry is None:
                _set(doc_id, status="failed", error="The file was not found in the bucket.")
            elif entry["status"] == "failed":
                err = entry.get("error", "")
                _set(doc_id, status="failed", error=err.split(": ", 1)[-1] if err.startswith("ValueError") else err)
            else:
                _set(doc_id, status="ready", chunks=entry.get("chunks"), pages=entry.get("pages"),
                     title=entry.get("title"), seconds=entry.get("seconds"))
        except Exception as e:
            log.exception("upload ingest failed for %s", doc_id)
            _set(doc_id, status="failed", error=f"{type(e).__name__}: {e}")


def get(doc_id: str) -> dict | None:
    with _jobs_lock:
        job = _jobs.get(doc_id)
        return dict(job) if job else None


def enqueue(doc_id: str, filename: str, title: str | None, replaced: bool, etag: str | None = None,
            source: str = "upload") -> dict:
    _set(doc_id, status="queued", filename=filename, title=title, replaced=replaced, error=None,
         chunks=None, pages=None, started=_now(), etag=etag, source=source)
    threading.Thread(target=_run, args=(doc_id,), daemon=True, name=f"ingest-{doc_id}").start()
    return next(j for j in all_jobs() if j["doc_id"] == doc_id)
