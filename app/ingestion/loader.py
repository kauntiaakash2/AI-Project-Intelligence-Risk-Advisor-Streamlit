"""Single entry point for turning an uploaded file into a normalized Document."""
from __future__ import annotations

import hashlib
from pathlib import Path

from app.config import SUPPORTED_EXTENSIONS, get_settings
from app.ingestion.parsers import PARSERS, IngestionError
from app.models import Document


def load_document(path: str | Path, original_name: str | None = None) -> Document:
    path = Path(path)
    name = original_name or path.name
    ext = Path(name).suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise IngestionError(
            f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    if not path.exists():
        raise IngestionError(f"File not found: {path}")

    size = path.stat().st_size
    if size == 0:
        raise IngestionError("File is empty.")
    if size > get_settings().max_upload_mb * 1024 * 1024:
        raise IngestionError(f"File exceeds {get_settings().max_upload_mb} MB limit.")

    source_type, parser = PARSERS[ext]
    sections, metadata = parser(path)

    digest = hashlib.sha1(path.read_bytes()).hexdigest()[:12]
    return Document(
        doc_id=digest,
        filename=name,
        source_type=source_type,
        sections=sections,
        metadata=metadata,
    )
