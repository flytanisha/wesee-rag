"""Parse + chunk local copies in data/raw/ (no Milvus) and report quality.

Writes data/chunks/<doc_id>.jsonl for inspection and checks that every ground-truth quote in
eval/questions.yaml falls inside at least one chunk of its document.

Usage: uv run python scripts/preview_chunks.py [doc-file-name ...]
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from app.textmatch import contains  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.embed.embedder import get_embedder  # noqa: E402
from app.ingest.chunk import chunk_document  # noqa: E402
from app.ingest.parse import parse  # noqa: E402
from app.storage.s3 import doc_id_from_key  # noqa: E402

RAW = Path("data/raw")
OUT = Path("data/chunks")


def main() -> None:
    s = get_settings()
    emb = get_embedder()
    files = [RAW / a for a in sys.argv[1:]] or sorted(p for p in RAW.iterdir() if p.suffix in {".pdf", ".docx", ".txt"})
    OUT.mkdir(parents=True, exist_ok=True)
    chunks_by_doc = {}
    print(f"{'document':42} {'sec':>5} {'blocks':>6} {'chunks':>6} {'tok min/avg/max':>16}")
    for f in files:
        t0 = time.time()
        blocks = parse(f)
        doc_id = doc_id_from_key(f.name)
        _, chunks = chunk_document(doc_id, blocks, emb.count_tokens, s.chunk_tokens, s.chunk_overlap_tokens)
        chunks_by_doc[f.name] = chunks
        with open(OUT / f"{doc_id}.jsonl", "w") as fh:
            for c in chunks:
                fh.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
        toks = [c.tokens for c in chunks]
        print(f"{f.name[:42]:42} {time.time() - t0:5.1f} {len(blocks):6} {len(chunks):6} "
              f"{min(toks):5}/{sum(toks) // len(toks):4}/{max(toks):4}")

    print(f"\ntotal chunks: {sum(len(c) for c in chunks_by_doc.values())}")

    qs = yaml.safe_load(Path("eval/questions.yaml").read_text())["questions"]
    missing = []
    for q in qs:
        for src in q.get("sources", []):
            if src["doc"] not in chunks_by_doc:
                continue
            hits = [c for c in chunks_by_doc[src["doc"]] if contains(c.text, src["quote"])]
            if not hits:
                missing.append((q["id"], src["doc"], src["quote"][:60]))
            elif src.get("page") and not any(c.page_start <= src["page"] <= c.page_end for c in hits):
                missing.append((q["id"], src["doc"], f"page mismatch {src['page']} vs "
                                f"{[(c.page_start, c.page_end) for c in hits]}"))
    if missing:
        print(f"\n{len(missing)} ground-truth quote(s) not inside a single chunk:")
        for m in missing:
            print("  ", *m)
    else:
        print("every ground-truth quote is inside a chunk ✅")


if __name__ == "__main__":
    main()
