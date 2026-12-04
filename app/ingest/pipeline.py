"""Ingestion: bucket -> parse -> chunk -> embed -> Milvus. Re-runnable without duplicates."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from app.config import get_settings
from app.embed.embedder import get_embedder
from app.ingest.chunk import chunk_document
from app.ingest.parse import parse
from app.storage import s3
from app.store import milvus

log = logging.getLogger(__name__)
CACHE = Path("data/cache")
REPORTS = Path("reports")
NO_TEXT = "No readable text found. If this is a scanned PDF, it needs OCR, which is turned off."
TITLES = yaml.safe_load((Path(__file__).parent / "titles.yaml").read_text(encoding="utf-8")) or {}


def title_for(doc: s3.StoredDoc) -> str:
    """titles.yaml, then the title given when uploading through the web page, then the file name."""
    return (TITLES.get(doc.doc_id) or s3.title_metadata(doc.key)
            or Path(doc.filename).stem.replace("-", " ").replace("_", " ").title())


def embed_input(section: str, text: str) -> str:
    """Section heading gives the chunk context for embedding; stored text stays an exact source slice."""
    return text if not section or text.startswith(section) else f"{section}\n{text}"


def ingest(force: bool = False, only: list[str] | None = None, recreate: bool = False) -> dict:
    s = get_settings()
    emb = get_embedder()
    milvus.ensure_collection(emb.dim, drop=recreate)

    docs = s3.list_documents()
    indexed = milvus.doc_etags()
    report = {"started": datetime.now(timezone.utc).isoformat(), "collection": s.milvus_collection,
              "bucket": s.s3_bucket, "documents": [], "removed": []}

    # documents deleted from the bucket -> remove from Milvus
    if not only:
        for doc_id in sorted(set(indexed) - {d.doc_id for d in docs}):
            milvus.delete_doc(doc_id)
            report["removed"].append(doc_id)

    for doc in docs:
        if only and doc.doc_id not in only and doc.filename not in only:
            continue
        entry = {"doc_id": doc.doc_id, "file": doc.key, "etag": doc.etag}
        if not force and indexed.get(doc.doc_id) == doc.etag:
            entry["status"] = "unchanged"
            report["documents"].append(entry)
            continue
        t0 = time.time()
        try:
            path = s3.download(doc, CACHE)
            blocks = parse(path)
            _, chunks = chunk_document(doc.doc_id, blocks, emb.count_tokens, s.chunk_tokens, s.chunk_overlap_tokens)
            if not chunks:
                raise ValueError(NO_TEXT)
            title = title_for(doc)
            vecs = emb.embed_documents([embed_input(c.section, c.text) for c in chunks], [title] * len(chunks))
            rows = [{
                "chunk_id": c.chunk_id, "doc_id": doc.doc_id, "etag": doc.etag, "chunk_index": c.index,
                "title": title, "source_path": f"s3://{s.s3_bucket}/{doc.key}", "doc_type": doc.ext.lstrip("."),
                "section": c.section[:1000], "page_start": c.page_start, "page_end": c.page_end,
                "char_start": c.char_start, "char_end": c.char_end, "text": c.text[: milvus.TEXT_MAX],
                "dense": v.tolist(),
            } for c, v in zip(chunks, vecs)]
            milvus.delete_doc(doc.doc_id)  # replace any previous version
            milvus.insert(rows)
            entry.update(status="ingested", title=title, blocks=len(blocks), chunks=len(chunks),
                         pages=max(c.page_end for c in chunks), seconds=round(time.time() - t0, 1))
        except Exception as e:  # keep going; report the failure
            log.exception("ingest failed for %s", doc.key)
            entry.update(status="failed", error=f"{type(e).__name__}: {e}")
        report["documents"].append(entry)
        log.info("%s: %s", doc.doc_id, entry["status"])

    report["finished"] = datetime.now(timezone.utc).isoformat()
    report["total_chunks"] = milvus.count()
    REPORTS.mkdir(exist_ok=True)
    out = REPORTS / f"ingest-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=2))
    report["report_file"] = str(out)
    return report
