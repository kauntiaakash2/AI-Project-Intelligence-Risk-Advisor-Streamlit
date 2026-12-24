"""KnowledgeBase: the one object the app and the agents talk to."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from app.config import get_settings
from app.ingestion.loader import load_document
from app.models import IngestResult
from app.rag.chunker import chunk_document
from app.rag.embedder import get_embedder
from app.rag.vector_store import VectorStore


class KnowledgeBase:
    def __init__(self, project_id: str):
        self.project_id = project_id
        self.store = VectorStore(project_id)

    def ingest_file(self, path: str | Path, original_name: str | None = None,
                    batch: str | None = None) -> IngestResult:
        s = get_settings()
        doc = load_document(path, original_name)
        chunks = chunk_document(doc, s.chunk_max_words, s.chunk_overlap_words)
        embeddings = get_embedder().embed([c.text for c in chunks])

        documents = self.store.list_documents()
        older_versions = [
            existing for existing in documents
            if existing["filename"] == doc.filename and existing["doc_id"] != doc.doc_id
        ]
        # A multi-file picker selection arrives as separate requests with one batch ID.
        same = next((d for d in documents if d["doc_id"] == doc.doc_id
                     and d["filename"] == doc.filename), None)
        if same:
            upload = {key: same[key] for key in ("upload_kind", "uploaded_at", "upload_batch")
                      if same.get(key)}
        else:
            first_batch = not documents or (batch and any(
                d["upload_kind"] == "initial" and d.get("upload_batch") == batch for d in documents))
            kind = "initial" if first_batch else "added"
            upload = {"upload_kind": "updated" if older_versions else kind,
                      "uploaded_at": datetime.now(timezone.utc).isoformat()}
            if batch:
                upload["upload_batch"] = batch
        for existing in older_versions:
            self.store.delete_document(existing["doc_id"])
        self.store.delete_document(doc.doc_id)          # replace any older version
        self.store.add_chunks(chunks, embeddings, upload)
        warnings = list(doc.metadata.get("warnings", []))
        if older_versions:
            warnings.append(f"Replaced {len(older_versions)} older version(s) of {doc.filename}")
        return IngestResult(
            doc_id=doc.doc_id, filename=doc.filename, source_type=doc.source_type,
            chunks_indexed=len(chunks), word_count=doc.word_count,
            warnings=warnings,
        )

    def retrieve(self, query: str, k: int = 5) -> list[dict]:
        if not query.strip():
            return []
        q_vec = get_embedder().embed([query])[0]
        hits = self.store.query(q_vec, k * 3)
        unique_hits = []
        seen: set[tuple[str, str]] = set()
        for hit in hits:
            text = " ".join(hit["text"].split())
            key = (hit["metadata"]["filename"], text)
            if key in seen:
                continue
            seen.add(key)
            unique_hits.append(hit)
            if len(unique_hits) == k:
                break
        return unique_hits

    def chunks(self) -> list[dict]:
        """Every indexed chunk, ordered by filename and position."""
        return self.store.all_chunks()

    def documents(self) -> list[dict]:
        return self.store.list_documents()

    def remove_document(self, doc_id: str) -> None:
        self.store.delete_document(doc_id)
