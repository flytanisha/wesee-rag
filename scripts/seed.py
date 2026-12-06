"""Load the bundled documents into the bucket, then index them.

Run inside the backend container at the client site (once, after the first start):

    podman compose exec backend python scripts/seed.py              # documents in /app/documents
    podman compose exec backend python scripts/seed.py --dir /other/folder

Files already in the bucket with the same name are skipped, so running it again is safe.
Indexing runs in the API's background queue (progress is shown in the web Library). If the API
is not reachable, the script indexes directly instead and prints a report when done.
"""

import argparse
import json
import mimetypes
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.storage import s3  # noqa: E402

API = "http://127.0.0.1:8000"


def api(method: str, path: str) -> dict:
    req = urllib.request.Request(API + path, method=method)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read() or b"{}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="documents", help="folder with the documents (default: documents)")
    a = ap.parse_args()

    folder = Path(a.dir)
    files = sorted(p for p in folder.iterdir()
                   if p.is_file() and p.suffix.lower() in s3.SUPPORTED) if folder.is_dir() else []
    if not files:
        print(f"no supported documents in {folder.resolve()} (types: {', '.join(sorted(s3.SUPPORTED))})")
        return 1

    in_bucket = {d.filename for d in s3.list_documents()}
    uploaded = 0
    for p in files:
        if p.name in in_bucket:
            print(f"  skip      {p.name} (already in the bucket)")
            continue
        ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        s3.upload(s3.key_for(p.name), p.read_bytes(), ctype)
        uploaded += 1
        print(f"  uploaded  {p.name}")
    print(f"\n{uploaded} uploaded, {len(files) - uploaded} already there")

    try:
        r = api("POST", "/documents/sync")
    except OSError as e:
        print(f"\nAPI not reachable ({e}); indexing directly in this process...")
        from app.ingest.pipeline import ingest
        rep = ingest()
        failed = [d for d in rep["documents"] if d["status"] == "failed"]
        for d in rep["documents"]:
            print(f"  {d['status']:10} {d['doc_id']}" + (f"  {d['error']}" if d.get("error") else ""))
        print(f"total chunks in Milvus: {rep['total_chunks']}")
        return 1 if failed else 0

    queued = r.get("added", []) + r.get("updated", [])
    print(f"\nindexing queued for {len(queued)} document(s)" if queued else "\nnothing new to index")
    if not queued:
        return 0
    print("progress (also visible in the web Library). Ctrl+C stops watching; indexing continues.\n")
    try:
        while True:
            jobs = {j["doc_id"]: j for j in api("GET", "/uploads").get("jobs", []) if j.get("doc_id") in queued}
            states = [jobs.get(d, {}).get("status", "queued") for d in queued]
            done = sum(s in ("ready", "failed") for s in states)
            print(f"  {time.strftime('%H:%M:%S')}  {done}/{len(queued)} done"
                  f"  ({states.count('processing')} processing, {states.count('failed')} failed)", flush=True)
            if done == len(queued):
                break
            time.sleep(30)
    except KeyboardInterrupt:
        print("\nstopped watching; indexing continues in the backend.")
        return 0
    for d in queued:
        j = jobs.get(d, {})
        print(f"  {j.get('status', '?'):10} {d}" + (f"  {j['error']}" if j.get("error") else ""))
    return 1 if "failed" in states else 0


if __name__ == "__main__":
    sys.exit(main())
