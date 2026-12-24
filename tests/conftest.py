import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
for name in ("GROQ_API_KEY", "GEMINI_API_KEY"):
    os.environ[name] = ""                       # tests never call a real AI service


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    """Each test gets empty storage and the offline search model."""
    from app.rag import vector_store
    monkeypatch.setenv("EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("INSIGHTS_AGENT_PAUSE_SECONDS", "0")
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path / "chroma"))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "projects"))
    vector_store._client.cache_clear()
    yield
    vector_store._client.cache_clear()


@pytest.fixture(scope="session")
def samples():
    return Path(__file__).resolve().parent.parent / "sample_docs"
