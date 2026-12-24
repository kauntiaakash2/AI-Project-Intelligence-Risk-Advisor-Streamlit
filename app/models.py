"""Document data models shared by ingestion, RAG and (later) the agents."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class Section:
    """A logical piece of a document: a PDF page, a DOCX block, or one CSV row."""
    text: str
    page: Optional[int] = None      # PDF page number (1-based), else None
    kind: str = "text"              # "text" | "table" | "row"


@dataclass
class Document:
    doc_id: str                     # stable hash of content -> re-uploads are idempotent
    filename: str
    source_type: str                # "pdf" | "docx" | "csv" | "txt"
    sections: list[Section]
    metadata: dict = field(default_factory=dict)   # pages, row_count, columns, warnings...

    @property
    def text(self) -> str:
        return "\n\n".join(s.text for s in self.sections)

    @property
    def word_count(self) -> int:
        return sum(len(s.text.split()) for s in self.sections)


@dataclass
class Chunk:
    chunk_id: str                   # f"{doc_id}_{index:04d}"
    doc_id: str
    filename: str
    source_type: str
    index: int
    text: str
    page_start: Optional[int] = None
    page_end: Optional[int] = None

    def metadata(self) -> dict:
        """Flat, Chroma-safe metadata (no None values)."""
        md = {
            "doc_id": self.doc_id,
            "filename": self.filename,
            "source_type": self.source_type,
            "chunk_index": self.index,
        }
        if self.page_start is not None:
            md["page_start"] = self.page_start
            md["page_end"] = self.page_end if self.page_end is not None else self.page_start
        return md


@dataclass
class IngestResult:
    doc_id: str
    filename: str
    source_type: str
    chunks_indexed: int
    word_count: int
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)
