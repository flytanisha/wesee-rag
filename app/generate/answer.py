"""Grounded answer generation with validated citations."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from app.generate.llm import get_llm
from app.generate.prompts import (ANSWER_SYSTEM, ANSWER_USER, NO_ANSWER, REWRITE_SYSTEM, REWRITE_USER,
                                  SUMMARY_SYSTEM, SUMMARY_USER, format_passages)

_CITE_ANY = re.compile(r"\[(\s*S\d+\s*(?:[,;]\s*S?\d+\s*)*)\]|\(?\b(?:[Ss]ource |[Pp]assage )?S(\d{1,2})\b(?!-)\)?")
_NUM = re.compile(r"\d+")


@dataclass
class Answer:
    text: str                       # answer with citations renumbered [1], [2] ...
    raw: str                        # model output as returned
    answered: bool                  # False for "not in the documents"
    citations: list[dict]           # one per cited chunk, in order of first citation
    invalid_citations: list[str] = field(default_factory=list)  # ids the model invented
    uncited_sentences: int = 0
    timings: dict = field(default_factory=dict)


def rewrite_question(question: str, history: list[dict]) -> str:
    """Turn a follow-up into a standalone question using the recent conversation."""
    if not history:
        return question
    lines = [f"{t['role'].capitalize()}: {t['content']}" for t in history[-6:]]
    out = get_llm().chat([
        {"role": "system", "content": REWRITE_SYSTEM},
        {"role": "user", "content": REWRITE_USER.format(history="\n".join(lines), question=question)},
    ], max_tokens=120)
    out = out.strip().strip('"').splitlines()[0].strip() if out.strip() else ""
    return out or question


def _process_citations(raw: str, chunks: list[dict]) -> tuple[str, list[dict], list[str]]:
    """Validate [S#] citations against the retrieved chunks and renumber them [1], [2], ..."""
    order: list[int] = []      # chunk indexes (0-based) in order of first citation
    invalid: list[str] = []

    def number(n: str) -> int | None:
        i = int(n) - 1
        if not 0 <= i < len(chunks):
            invalid.append(f"S{n}")
            return None
        if i not in order:
            order.append(i)
        return order.index(i) + 1

    def repl(m: re.Match) -> str:
        if m.group(1) is not None:  # bracketed: [S1] or [S1, S3]
            nums = sorted({x for x in (number(n) for n in _NUM.findall(m.group(1))) if x})
            return "".join(f"[{x}]" for x in nums)  # invalid ids are dropped from the text
        x = number(m.group(2))      # bare label the model leaked: "According to S1, ..."
        return f"[{x}]" if x else "a source"

    # one left-to-right pass so [1] is always the first source mentioned
    text = _CITE_ANY.sub(repl, raw)
    text = re.sub(r"\s+([.,;:])", r"\1", re.sub(r"[ \t]{2,}", " ", text)).strip()
    citations = []
    for n, i in enumerate(order, start=1):
        c = chunks[i]
        citations.append({
            "n": n, "source_label": f"S{i + 1}", "chunk_id": c["chunk_id"], "doc_id": c["doc_id"],
            "title": c["title"], "source_path": c["source_path"], "section": c.get("section"),
            "page_start": c.get("page_start"), "page_end": c.get("page_end"),
            "char_start": c.get("char_start"), "char_end": c.get("char_end"), "text": c["text"],
            "retrieval_rank": c.get("rank"), "retrieval_score": c.get("score"),
        })
    return text, citations, invalid


def _uncited_sentences(text: str) -> int:
    sents = [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", text) if len(s.split()) >= 5]
    return sum(1 for s in sents if not re.search(r"\[\d+\]", s))


def generate_answer(question: str, chunks: list[dict], summary: bool = False) -> Answer:
    """summary=True: chunks span whole documents in reading order; use the summary prompt."""
    t = time.perf_counter()
    if not chunks:
        return Answer(text=NO_ANSWER, raw="", answered=False, citations=[])
    system, user = (SUMMARY_SYSTEM, SUMMARY_USER) if summary else (ANSWER_SYSTEM, ANSWER_USER)
    raw = get_llm().chat([
        {"role": "system", "content": system},
        {"role": "user", "content": user.format(passages=format_passages(chunks), question=question)},
    ], max_tokens=1200 if summary else 800)
    timings = {"llm_ms": round((time.perf_counter() - t) * 1000)}
    if not raw or raw.strip().rstrip(".").lower() == NO_ANSWER.rstrip(".").lower():
        return Answer(text=NO_ANSWER, raw=raw, answered=False, citations=[], timings=timings)
    text, citations, invalid = _process_citations(raw, chunks)
    answered = bool(citations) and not text.lower().startswith(NO_ANSWER.rstrip(".").lower())
    return Answer(text=text, raw=raw, answered=answered, citations=citations, invalid_citations=invalid,
                  uncited_sentences=_uncited_sentences(text), timings=timings)
