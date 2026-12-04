"""Heading-aware chunking with stable ids, page ranges and character offsets.

Every chunk's text is an exact slice of the document's parsed text (`full_text[char_start:char_end]`),
so offsets always point back to the source. Chunks do not cross a section boundary, except that a
very small section is merged into the next one to avoid near-empty chunks.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from app.ingest.parse import Block

SEPARATOR = "\n\n"
_SENT_END = re.compile(r"(?<=[.!?;:])\s+")


@dataclass
class Unit:
    start: int
    end: int
    page: int
    section: str
    tokens: int
    is_heading: bool = False
    page_end: int = 0


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    index: int
    text: str
    section: str
    page_start: int
    page_end: int
    char_start: int
    char_end: int
    tokens: int


def build_full_text(blocks: list[Block]) -> tuple[str, list[tuple[int, int]]]:
    parts, spans, pos = [], [], 0
    for b in blocks:
        if parts:
            pos += len(SEPARATOR)
        spans.append((pos, pos + len(b.text)))
        parts.append(b.text)
        pos += len(b.text)
    return SEPARATOR.join(parts), spans


def _split_long(text: str, base: int, max_tokens: int, count: Callable[[str], int]) -> list[tuple[int, int]]:
    """Split one long block into pieces under max_tokens, at sentence ends (or words if needed)."""
    pieces: list[tuple[int, int]] = []
    starts = [0] + [m.end() for m in _SENT_END.finditer(text)]
    sents = [(s, e) for s, e in zip(starts, starts[1:] + [len(text)]) if text[s:e].strip()]
    cur_s = cur_e = None
    for s, e in sents:
        if cur_s is None:
            cur_s, cur_e = s, e
        elif count(text[cur_s:e]) <= max_tokens:
            cur_e = e
        else:
            pieces.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    if cur_s is not None:
        pieces.append((cur_s, cur_e))

    out = []
    for s, e in pieces:  # a single sentence can still be too long (e.g. tables): split on whitespace
        if count(text[s:e]) <= max_tokens:
            out.append((s, e))
            continue
        words = [(m.start(), m.end()) for m in re.finditer(r"\S+", text[s:e])]
        ws = None
        for a, b in words:
            if ws is None:
                ws, we = a, b
            elif count(text[s + ws:s + b]) <= max_tokens:
                we = b
            else:
                out.append((s + ws, s + we))
                ws, we = a, b
        if ws is not None:
            out.append((s + ws, s + we))
    return [(base + s, base + e) for s, e in out]


def chunk_document(
    doc_id: str,
    blocks: list[Block],
    count_tokens: Callable[[str], int],
    max_tokens: int = 400,
    overlap_tokens: int = 60,
    min_tokens: int = 80,
) -> tuple[str, list[Chunk]]:
    full_text, spans = build_full_text(blocks)

    units: list[Unit] = []
    for b, (s, e) in zip(blocks, spans):
        n = count_tokens(b.text)
        if n <= max_tokens:
            units.append(Unit(s, e, b.page, b.section, n, b.label == "heading", b.page_end))
        else:
            for ps, pe in _split_long(b.text, s, max_tokens, count_tokens):
                units.append(Unit(ps, pe, b.page, b.section, count_tokens(full_text[ps:pe]), False, b.page_end))

    chunks: list[Chunk] = []
    buf: list[Unit] = []

    def buf_tokens() -> int:
        return count_tokens(full_text[buf[0].start:buf[-1].end]) if buf else 0

    def flush(keep_overlap: bool) -> None:
        nonlocal buf
        content = [u for u in buf if not u.is_heading]
        if not content:
            return
        s, e = buf[0].start, buf[-1].end
        # section = the section most of the content belongs to
        sections = [u.section for u in content]
        section = max(set(sections), key=sections.count)
        pages = [u.page for u in buf] + [u.page_end for u in buf]
        chunks.append(Chunk(
            chunk_id=f"{doc_id}#{len(chunks):04d}", doc_id=doc_id, index=len(chunks),
            text=full_text[s:e], section=section, page_start=min(pages), page_end=max(pages),
            char_start=s, char_end=e, tokens=count_tokens(full_text[s:e]),
        ))
        if not keep_overlap:
            buf = []
            return
        tail, total = [], 0
        for u in reversed(buf):  # carry trailing units (not headings) as overlap
            if u.is_heading or total + u.tokens > overlap_tokens:
                break
            tail.insert(0, u)
            total += u.tokens
        buf = tail

    prev_section = None
    for u in units:
        new_section = u.section != prev_section and prev_section is not None
        if new_section and buf and buf_tokens() >= min_tokens:
            flush(keep_overlap=False)  # do not carry overlap across sections
        elif buf and count_tokens(full_text[buf[0].start:u.end]) > max_tokens:
            flush(keep_overlap=True)
            # overlap might still push us over: drop it if so
            if buf and count_tokens(full_text[buf[0].start:u.end]) > max_tokens:
                buf = []
        buf.append(u)
        prev_section = u.section
    if buf:
        flush(keep_overlap=False)
    return full_text, chunks
