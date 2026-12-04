"""Validate eval/questions.yaml against the documents in data/raw/.

Checks that every source quote appears (after normalising whitespace and quote characters)
on the stated page of the stated document, and that the file is well formed.

Usage:
    uv run python eval/check_questions.py
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import yaml
from docx import Document
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
QFILE = ROOT / "eval" / "questions.yaml"
TYPES = {"factual", "keyword", "table", "multi_passage", "multi_doc", "conflict", "unanswerable", "follow_up"}

_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', " ": " "})


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.translate(_QUOTES)).strip().lower()


@lru_cache
def pages(doc: str) -> list[str]:
    """Normalised text per page (PDF) or a single 'page' for DOCX/TXT."""
    path = RAW / doc
    if path.suffix == ".pdf":
        return [norm(p.extract_text() or "") for p in PdfReader(path).pages]
    if path.suffix == ".docx":
        return [norm("\n".join(p.text for p in Document(path).paragraphs))]
    return [norm(path.read_text(encoding="utf-8"))]


def main() -> int:
    data = yaml.safe_load(QFILE.read_text(encoding="utf-8"))
    qs = data["questions"]
    errors: list[str] = []

    ids = [q["id"] for q in qs]
    for dup in [i for i, n in Counter(ids).items() if n > 1]:
        errors.append(f"duplicate id {dup}")

    for q in qs:
        qid = q["id"]
        if q.get("type") not in TYPES:
            errors.append(f"{qid}: unknown type {q.get('type')!r}")
        for field in ("question", "answer"):
            if not q.get(field):
                errors.append(f"{qid}: missing {field}")
        if q["type"] == "unanswerable":
            if q.get("sources"):
                errors.append(f"{qid}: unanswerable question should have no sources")
            continue
        if not q.get("sources"):
            errors.append(f"{qid}: no sources")
        for s in q.get("sources", []):
            doc, page, quote = s["doc"], s.get("page"), s["quote"]
            if not (RAW / doc).exists():
                errors.append(f"{qid}: document not found: {doc}")
                continue
            texts = pages(doc)
            nq = norm(quote)
            if page is None:
                if nq not in texts[0]:
                    errors.append(f"{qid}: quote not found in {doc}: {quote[:70]!r}")
                continue
            if not 1 <= page <= len(texts):
                errors.append(f"{qid}: page {page} out of range for {doc} ({len(texts)} pages)")
                continue
            if nq not in texts[page - 1]:
                found = [i + 1 for i, t in enumerate(texts) if nq in t]
                hint = f" (found on page {found})" if found else ""
                errors.append(f"{qid}: quote not on {doc} p{page}{hint}: {quote[:70]!r}")

    print(f"{len(qs)} questions | types: {dict(Counter(q['type'] for q in qs))}")
    print(f"documents covered: {len({s['doc'] for q in qs for s in q.get('sources', [])})}")
    if errors:
        print(f"\n{len(errors)} problem(s):")
        for e in errors:
            print("  -", e)
        return 1
    print("all source quotes verified ✅")
    return 0


if __name__ == "__main__":
    sys.exit(main())
