"""Embedding backends behind one tiny interface: embed(list[str]) -> list[list[float]]."""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from typing import Protocol

import numpy as np

from app.config import get_settings


class Embedder(Protocol):
    dim: int
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    """Local model (downloads ~90 MB on first run, then works offline)."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        get_dimension = getattr(self.model, "get_embedding_dimension", None)
        if get_dimension is None:
            get_dimension = self.model.get_sentence_embedding_dimension
        dimension = get_dimension()
        if dimension is None:
            raise ValueError(f"Embedding model '{model_name}' did not report a dimension.")
        self.dim = dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
        vecs = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return vecs.tolist()


class OnnxEmbedder:
    """The same all-MiniLM-L6-v2 model run by ONNX, so the app installs without PyTorch."""
    dim = 384

    def __init__(self):
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
        self.model = ONNXMiniLM_L6_V2()

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self.model(texts)] if texts else []


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder. No downloads, no network.

    Quality is far below a real model; use it for tests and offline smoke runs only.
    """

    def __init__(self, dim: int = 384):
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = np.zeros(self.dim, dtype=np.float32)
            for tok in re.findall(r"[a-z0-9]+", t.lower()):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                v[h % self.dim] += 1.0
            n = np.linalg.norm(v)
            out.append((v / n if n else v).tolist())
        return out


@lru_cache(maxsize=4)
def _build(backend: str, model: str) -> Embedder:
    if backend == "hash":
        return HashEmbedder()
    if backend == "onnx":
        return OnnxEmbedder()
    if backend in ("sentence-transformers", "st"):
        return SentenceTransformerEmbedder(model)
    raise ValueError(f"Unknown EMBEDDING_BACKEND '{backend}'")


def get_embedder() -> Embedder:
    s = get_settings()
    return _build(s.embedding_backend, s.embedding_model)
