"""Readable previews of stored documents for the web page (browsers cannot display .docx)."""

from __future__ import annotations

import io

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph


def docx_blocks(data: bytes) -> list[dict]:
    """Body of a .docx in reading order: headings, paragraphs (list items marked) and tables.

    Returned as plain data, not HTML, so the page renders it as text and nothing in the file can inject markup.
    """
    doc = Document(io.BytesIO(data))
    blocks: list[dict] = []
    for el in doc.element.body.iterchildren():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = Paragraph(el, doc)
            text = p.text.strip()
            if not text:
                continue
            style = (p.style.name if p.style is not None else "") or ""
            if style.lower().startswith("heading") or style == "Title":
                level = int(style.split()[-1]) if style.split()[-1].isdigit() else 1
                blocks.append({"type": "heading", "level": min(level, 4), "text": text})
            elif "list" in style.lower():
                blocks.append({"type": "list_item", "text": text})
            else:
                blocks.append({"type": "paragraph", "text": text})
        elif tag == "tbl":
            rows = []
            for row in Table(el, doc).rows:
                cells, seen = [], set()
                for c in row.cells:          # merged cells repeat: keep each once
                    if id(c._tc) in seen:
                        continue
                    seen.add(id(c._tc))
                    cells.append(c.text.strip())
                rows.append(cells)
            if rows:
                blocks.append({"type": "table", "rows": rows})
    return blocks
