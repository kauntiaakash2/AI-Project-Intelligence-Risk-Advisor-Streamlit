import sys
from types import SimpleNamespace

import pytest

from app.rag.embedder import SentenceTransformerEmbedder


def test_sentence_transformer_uses_renamed_dimension_method(monkeypatch):
    class FakeModel:
        def get_embedding_dimension(self):
            return 42

        def get_sentence_embedding_dimension(self):
            raise AssertionError("legacy method should not be called")

    fake_module = SimpleNamespace(SentenceTransformer=lambda _: FakeModel())
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    assert SentenceTransformerEmbedder("fake-model").dim == 42


def test_sentence_transformer_falls_back_to_legacy_dimension_method(monkeypatch):
    class FakeModel:
        def get_sentence_embedding_dimension(self):
            return 24

    fake_module = SimpleNamespace(SentenceTransformer=lambda _: FakeModel())
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    assert SentenceTransformerEmbedder("fake-model").dim == 24


def test_sentence_transformer_rejects_missing_dimension(monkeypatch):
    class FakeModel:
        def get_embedding_dimension(self):
            return None

    fake_module = SimpleNamespace(SentenceTransformer=lambda _: FakeModel())
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    with pytest.raises(ValueError, match="did not report a dimension"):
        SentenceTransformerEmbedder("fake-model")
