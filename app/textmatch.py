"""Layout-insensitive text matching, used to map ground-truth quotes to chunks.

Parsers format the same text differently (Markdown tables, list numbering, '6th' vs '6 th',
curly quotes, line breaks), so comparison is on the sequence of word and number tokens only.
"""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z]+|[0-9]+")


def tokens(s: str) -> str:
    return " ".join(_TOKEN.findall(s.lower()))


def contains(haystack: str, needle: str) -> bool:
    n = tokens(needle)
    return bool(n) and f" {n} " in f" {tokens(haystack)} "
