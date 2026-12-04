"""Ingest documents from the bucket into Milvus.

    uv run python scripts/ingest.py               # new / changed documents only
    uv run python scripts/ingest.py --force       # re-ingest everything
    uv run python scripts/ingest.py --recreate    # drop and rebuild the collection
    uv run python scripts/ingest.py --doc india-2004
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ingest.pipeline import ingest  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--recreate", action="store_true")
    ap.add_argument("--doc", action="append", help="doc_id or file name (repeatable)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("docling", "httpx", "pymilvus", "sentence_transformers", "botocore", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    r = ingest(force=a.force, only=a.doc, recreate=a.recreate)
    print(f"\n{'document':40} {'status':10} {'chunks':>6} {'sec':>6}")
    for d in r["documents"]:
        print(f"{d['doc_id'][:40]:40} {d['status']:10} {d.get('chunks', ''):>6} {d.get('seconds', ''):>6}"
              + (f"  {d['error']}" if d.get("error") else ""))
    if r["removed"]:
        print("removed:", ", ".join(r["removed"]))
    print(f"\ntotal chunks in Milvus: {r['total_chunks']}   report: {r['report_file']}")
    sys.exit(1 if any(d["status"] == "failed" for d in r["documents"]) else 0)
