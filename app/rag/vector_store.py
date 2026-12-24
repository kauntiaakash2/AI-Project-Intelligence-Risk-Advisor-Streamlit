"""ChromaDB wrapper. One collection per project keeps projects fully isolated."""
from __future__ import annotations

import re
import threading
from functools import lru_cache

import chromadb

from app.config import get_settings
from app.models import Chunk

_PROJECT_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,50}\Z")


def _collection_name(project_id: str) -> str:
    if not _PROJECT_ID_PATTERN.fullmatch(project_id):
        raise ValueError("Project ID must be 1-50 characters using only letters, digits, '_' or '-'.")
    return f"project_{project_id}"


@lru_cache(maxsize=8)
def _client(path: str) -> chromadb.ClientAPI:
    return chromadb.PersistentClient(path=path)


# Chroma fails if two requests open the same database at once, so the first opens it while others wait.
_open_lock = threading.Lock()


class VectorStore:
    def __init__(self, project_id: str):
        self.project_id = project_id
        with _open_lock:
            self.col = _client(get_settings().chroma_path).get_or_create_collection(
                name=_collection_name(project_id), metadata={"hnsw:space": "cosine"}
            )

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]],
                   upload: dict | None = None) -> None:
        if not chunks:
            return
        self.col.upsert(                      # upsert => re-uploading a file is safe
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=embeddings,
            metadatas=[{**c.metadata(), **(upload or {})} for c in chunks],
        )

    def query(self, embedding: list[float], k: int = 5) -> list[dict]:
        total = self.col.count()
        if total == 0:
            return []
        res = self.col.query(query_embeddings=[embedding], n_results=min(k, total))
        hits = []
        for i in range(len(res["ids"][0])):
            hits.append({
                "chunk_id": res["ids"][0][i],
                "text": res["documents"][0][i],
                "metadata": res["metadatas"][0][i],
                "score": round(1.0 - res["distances"][0][i], 4),   # cosine similarity
            })
        return hits

    def all_chunks(self) -> list[dict]:
        data = self.col.get(include=["documents", "metadatas"])
        chunks = [{"chunk_id": i, "text": text, "metadata": md}
                  for i, text, md in zip(data["ids"], data["documents"], data["metadatas"])]
        return sorted(chunks, key=lambda c: (c["metadata"]["filename"], c["metadata"]["chunk_index"]))

    def list_documents(self) -> list[dict]:
        data = self.col.get(include=["metadatas"])
        docs: dict[str, dict] = {}
        for md in data["metadatas"]:
            d = docs.setdefault(md["doc_id"], {
                "doc_id": md["doc_id"], "filename": md["filename"],
                "source_type": md["source_type"], "chunks": 0,
                # Documents indexed before upload tracking form the existing baseline.
                "upload_kind": md.get("upload_kind", "initial"),
                "uploaded_at": md.get("uploaded_at"),
                "upload_batch": md.get("upload_batch"),
            })
            d["chunks"] += 1
        return sorted(docs.values(), key=lambda d: d["filename"])

    def delete_document(self, doc_id: str) -> None:
        self.col.delete(where={"doc_id": doc_id})

    def count(self) -> int:
        return self.col.count()
