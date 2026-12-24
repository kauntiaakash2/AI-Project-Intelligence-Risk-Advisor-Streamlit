"""Paragraph-aware chunking with word overlap.

- Text/PDF/DOCX: paragraphs are packed into chunks of <= max_words, with the last
  `overlap_words` words repeated at the start of the next chunk so context isn't cut.
- CSV: rows are never split or overlapped; they are grouped whole.
"""
from __future__ import annotations

import re

from app.models import Chunk, Document


def _units(doc: Document, max_words: int) -> list[tuple[str, int | None]]:
    units: list[tuple[str, int | None]] = []
    for s in doc.sections:
        if s.kind == "row":
            units.append((s.text, s.page))
            continue
        for para in re.split(r"\n\s*\n", s.text):
            para = para.strip()
            if not para:
                continue
            words = para.split()
            for i in range(0, len(words), max_words):  # split oversized paragraphs
                units.append((" ".join(words[i:i + max_words]), s.page))
    return units


def chunk_document(doc: Document, max_words: int = 200, overlap_words: int = 30) -> list[Chunk]:
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if overlap_words >= max_words:
        raise ValueError("overlap_words must be smaller than max_words")

    is_rows = doc.source_type == "csv"
    overlap = 0 if is_rows else overlap_words
    sep = "\n" if is_rows else "\n\n"

    chunks: list[Chunk] = []
    cur: list[str] = []
    cur_words = 0
    pages: list[int] = []
    carry = ""

    def flush() -> None:
        nonlocal cur, cur_words, pages, carry
        if not cur:
            return
        body = sep.join(cur)
        text = (carry + " " + body).strip() if carry else body
        idx = len(chunks)
        chunks.append(Chunk(
            chunk_id=f"{doc.doc_id}_{idx:04d}",
            doc_id=doc.doc_id, filename=doc.filename, source_type=doc.source_type,
            index=idx, text=text,
            page_start=min(pages) if pages else None,
            page_end=max(pages) if pages else None,
        ))
        carry = " ".join(body.split()[-overlap:]) if overlap else ""
        cur, cur_words, pages = [], 0, []

    for text, page in _units(doc, max_words):
        n = len(text.split())
        if cur and cur_words + n > max_words:
            flush()
        cur.append(text)
        cur_words += n
        if page is not None:
            pages.append(page)
    flush()
    return chunks
