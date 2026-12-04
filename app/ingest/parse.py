"""Turn a document file into an ordered list of text blocks with page and section.

PDF and DOCX use Docling (IBM, MIT). OCR is OFF: the corpus has a text layer, and the only
OCR engine allowed by the project rules is Tesseract (RapidOCR is blocked in pyproject.toml).
TXT is parsed directly, using numbered upper-case lines ("1. OVERVIEW") as section headings.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

SKIP_LABELS = {"picture", "page_header", "page_footer", "chart"}
HEADING_LABELS = {"section_header", "title"}


@dataclass
class Block:
    text: str
    page: int            # first page, 1-based; 0 when the format has no pages (DOCX, TXT)
    section: str         # nearest heading above this block ("" if none)
    label: str           # text / list_item / table / caption / heading
    page_end: int = 0    # last page (a paragraph can continue onto the next page)

    def __post_init__(self):
        self.page_end = max(self.page_end, self.page)


@lru_cache
def _converter():
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _boilerplate(items: list[tuple[str, int]], n_pages: int) -> set[str]:
    """Short lines that repeat on many pages (running headers/footers like 'Module - IV')."""
    if n_pages < 3:
        return set()
    pages_by_text: dict[str, set[int]] = defaultdict(set)
    for text, page in items:
        if len(text) <= 60:
            pages_by_text[text.lower()].add(page)
    return {t for t, pages in pages_by_text.items() if len(pages) >= max(3, 0.3 * n_pages)}


def _parse_docling(path: Path) -> list[Block]:
    doc = _converter().convert(str(path)).document
    raw = []  # (label, text, page, page_end)
    for item, _level in doc.iterate_items():
        label = str(item.label).split(".")[-1].lower()
        if label in SKIP_LABELS:
            continue
        provs = getattr(item, "prov", None) or []
        page = min((p.page_no for p in provs), default=0)
        page_end = max((p.page_no for p in provs), default=0)
        if label == "table":
            text = item.export_to_markdown(doc=doc)
        else:
            text = getattr(item, "text", "") or ""
        text = text.strip()
        if text:
            raw.append((label, text, page, page_end))

    n_pages = len({p for _, _, p, _ in raw if p})
    boiler = _boilerplate([(_norm(t), p) for l, t, p, _ in raw if l != "table"], n_pages)

    blocks: list[Block] = []
    section = ""
    for label, text, page, page_end in raw:
        nt = _norm(text)
        if label != "table" and (nt.lower() in boiler or re.fullmatch(r"[\d\s]+", nt)):
            continue  # running header/footer or bare page number
        if label in HEADING_LABELS:
            section = nt
            blocks.append(Block(nt, page, section, "heading", page_end))
        else:
            blocks.append(Block(text if label == "table" else nt, page, section, label, page_end))
    return blocks


_TXT_HEADING = re.compile(r"^(\d+\.\s+)?[A-Z][A-Z0-9 ,&()\-/']{3,}$")


def _parse_txt(path: Path) -> list[Block]:
    text = path.read_text(encoding="utf-8")
    blocks: list[Block] = []
    section = ""
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if "\n" not in para and _TXT_HEADING.match(para):
            section = para
            blocks.append(Block(para, 0, section, "heading"))
        elif para.lstrip().startswith(("|", "-" * 5)) or "|" in para.splitlines()[0]:
            blocks.append(Block(para, 0, section, "table"))  # keep table layout
        else:
            blocks.append(Block(_norm(para) if not para.lstrip().startswith("-") else para, 0, section, "text"))
    return blocks


def parse(path: Path) -> list[Block]:
    ext = path.suffix.lower()
    if ext == ".txt":
        return _parse_txt(path)
    if ext in {".pdf", ".docx"}:
        return _parse_docling(path)
    raise ValueError(f"unsupported file type: {ext}")
