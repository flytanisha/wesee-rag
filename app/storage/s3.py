"""Object storage (IBM Cloud Object Storage bucket attached to watsonx.data) access."""

from __future__ import annotations

import re
from urllib.parse import quote, unquote
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import boto3
from botocore.config import Config

from app.config import get_settings

SUPPORTED = {".pdf", ".docx", ".txt"}


@dataclass(frozen=True)
class StoredDoc:
    key: str          # object key in the bucket
    doc_id: str       # stable id derived from the key
    filename: str
    ext: str
    etag: str         # changes when the file content changes
    size: int


def doc_id_from_key(key: str) -> str:
    """'India 2004.pdf' -> 'india-2004'. Stable as long as the file name does not change."""
    stem = Path(key).stem.lower()
    return re.sub(r"[^a-z0-9]+", "-", stem).strip("-")


@lru_cache
def client():
    s = get_settings()
    return boto3.client(
        "s3",
        endpoint_url=s.s3_endpoint,
        aws_access_key_id=s.s3_access_key.get_secret_value(),
        aws_secret_access_key=s.s3_secret_key.get_secret_value(),
        region_name=s.s3_region,
        verify=s.s3_verify_ssl,
        config=Config(s3={"addressing_style": "path"}, signature_version="s3v4"),
    )


def list_documents() -> list[StoredDoc]:
    s = get_settings()
    docs = []
    for page in client().get_paginator("list_objects_v2").paginate(Bucket=s.s3_bucket, Prefix=s.s3_prefix):
        for o in page.get("Contents", []):
            key = o["Key"]
            ext = Path(key).suffix.lower()
            if ext not in SUPPORTED or key.endswith("/"):
                continue
            docs.append(StoredDoc(key=key, doc_id=doc_id_from_key(key), filename=Path(key).name,
                                  ext=ext, etag=o["ETag"].strip('"'), size=o["Size"]))
    ids = [d.doc_id for d in docs]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"file names map to the same doc_id: {dupes}. Rename one of them.")
    return sorted(docs, key=lambda d: d.doc_id)


def download(doc: StoredDoc, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / doc.filename
    client().download_file(get_settings().s3_bucket, doc.key, str(path))
    return path


def key_for(filename: str) -> str:
    return get_settings().s3_prefix + filename


def upload(key: str, data: bytes, content_type: str, title: str | None = None) -> None:
    """Store a file. The display title goes in object metadata (URL-encoded: S3 metadata must be ASCII)."""
    meta = {"title": quote(title, safe=" ")} if title else {}
    client().put_object(Bucket=get_settings().s3_bucket, Key=key, Body=data, ContentType=content_type, Metadata=meta)


def delete(key: str) -> None:
    client().delete_object(Bucket=get_settings().s3_bucket, Key=key)


def title_metadata(key: str) -> str | None:
    """Title given at upload time, if any."""
    try:
        meta = client().head_object(Bucket=get_settings().s3_bucket, Key=key).get("Metadata", {})
    except Exception:
        return None
    return unquote(meta["title"]) if meta.get("title") else None
