"""Format-specific parsers. Each returns (sections, metadata)."""
from __future__ import annotations

import csv
import io
import re
from pathlib import Path

from app.models import Section


class IngestionError(Exception):
    """Raised when a file cannot be turned into usable text."""


def parse_pdf(path: Path) -> tuple[list[Section], dict]:
    import pdfplumber

    sections: list[Section] = []
    warnings: list[str] = []
    try:
        with pdfplumber.open(path) as pdf:
            n_pages = len(pdf.pages)
            for i, page in enumerate(pdf.pages, start=1):
                text = (page.extract_text() or "").strip()
                text = re.sub(r"\(cid:\d+\)", "\u2022", text)      # unmapped glyphs, usually bullets
                if not text:
                    warnings.append(f"Page {i} has no extractable text (scanned image?)")
                    continue
                sections.append(Section(text=text, page=i, kind="text"))
    except Exception as exc:  # corrupt / encrypted files
        raise IngestionError(f"Could not read PDF: {exc}") from exc

    if not sections:
        raise IngestionError(
            "PDF contains no extractable text. It may be a scanned document; OCR is not supported yet."
        )
    return sections, {"pages": n_pages, "warnings": warnings}


def parse_docx(path: Path) -> tuple[list[Section], dict]:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        document = docx.Document(str(path))
    except Exception as exc:
        raise IngestionError(f"Could not read DOCX: {exc}") from exc

    sections: list[Section] = []
    # Walk the body in order so tables stay next to the text that introduces them.
    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = Paragraph(child, document)
            text = p.text.strip()
            if not text:
                continue
            style_name = getattr(p.style, "name", "") or ""
            if style_name.lower().startswith("heading"):
                text = f"## {text}"
            sections.append(Section(text=text, kind="text"))
        elif tag == "tbl":
            table = Table(child, document)
            rows = []
            for row in table.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                if any(cells):
                    rows.append(" | ".join(cells))
            if rows:
                sections.append(Section(text="\n".join(rows), kind="table"))

    if not sections:
        raise IngestionError("DOCX contains no text.")
    return sections, {"warnings": []}


def _decode(raw: bytes) -> str:
    """Decode text. UTF-16 needs a BOM: without one, almost any even-length file "decodes" as UTF-16."""
    encodings = ("utf-16",) if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else ("utf-8-sig", "cp1252", "latin-1")
    for enc in encodings:
        try:
            return raw.decode(enc)
        except UnicodeError:
            continue
    raise IngestionError("File could not be decoded as text.")


def _read_rows(text: str, delimiter: str) -> tuple[list[list[str]], bool]:
    """Return (records, clean). Loosely quoted files are still read, but an unclosed quote is an error."""
    def read(strict: bool) -> list[list[str]]:
        return list(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=strict))
    try:
        return read(True), True
    except csv.Error as exc:
        if "unexpected end" in str(exc):
            raise
        return read(False), False


def _parse_rows(text: str) -> tuple[list[list[str]], bool]:
    """Pick the delimiter that splits the header and agrees best with the rows below it."""
    best = None
    error: Exception | None = None
    for delimiter in (",", ";", "\t", "|"):
        try:
            rows, clean = _read_rows(text, delimiter)
        except csv.Error as exc:
            error = exc
            continue
        filled = [row for row in rows if any(cell.strip() for cell in row)]
        width = len(filled[0]) if filled else 0
        matching = sum(len(row) == width for row in filled[1:]) / max(1, len(filled) - 1)
        # A one-column reading only wins when no delimiter splits the header.
        rank = (width > 1, matching, width)
        if best is None or rank > best[0]:
            best = (rank, rows, clean)
    if best is None:
        raise IngestionError(f"Could not read CSV: {error}") from error
    return best[1], best[2]


def parse_csv(path: Path) -> tuple[list[Section], dict]:
    """Turn each row into a readable 'Column: value | Column: value' line.

    Raw CSV text embeds poorly; labelled rows keep column meaning attached to values.
    """
    rows, clean = _parse_rows(_decode(path.read_bytes()))
    warnings = [] if clean else ["CSV has irregular quoting; check the imported values."]

    def tidy(cell: str) -> str:
        return " ".join(cell.split())                      # one record stays on one line

    records = [(number, [tidy(cell) for cell in row]) for number, row in enumerate(rows, start=1)]
    records = [(number, row) for number, row in records if any(row)]     # skip completely empty rows
    if len(records) < 2:
        raise IngestionError("CSV has no data rows.")

    header = records[0][1]
    while header and not header[-1]:                       # a trailing delimiter is not a column
        header.pop()
    columns = [name or f"Column {i}" for i, name in enumerate(header, start=1)]
    sections: list[Section] = []
    uneven: list[int] = []
    for number, row in records[1:]:
        extra = [cell for cell in row[len(columns):] if cell]
        if extra or len(row) < len(columns):
            uneven.append(number)
        row = row[:len(columns)] + [""] * (len(columns) - len(row))
        # Keep blank cells visible so the agents can see "no owner" / "no dependency"
        parts = [f"{col}: {val or '(blank)'}" for col, val in zip(columns, row)]
        parts += [f"Extra cell: {cell}" for cell in extra]
        sections.append(Section(text=" | ".join(parts), kind="row"))
    if uneven:
        shown = ", ".join(map(str, uneven[:10])) + (f" and {len(uneven) - 10} more" if len(uneven) > 10 else "")
        warnings.append(f"Row(s) {shown} do not have {len(columns)} cells like the header; check for unquoted "
                        "delimiters or missing values.")
    return sections, {"row_count": len(sections), "columns": columns, "warnings": warnings}


def parse_text(path: Path) -> tuple[list[Section], dict]:
    text = _decode(path.read_bytes()).strip()
    if not text:
        raise IngestionError("Text file is empty.")
    return [Section(text=text, kind="text")], {"warnings": []}


PARSERS = {
    ".pdf": ("pdf", parse_pdf),
    ".docx": ("docx", parse_docx),
    ".csv": ("csv", parse_csv),
    ".txt": ("txt", parse_text),
    ".md": ("txt", parse_text),
}
