import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from app.ingestion.loader import load_document
from app.models import Chunk, Document, Section
from app.rag.chunker import chunk_document
from app.rag.embedder import get_embedder
from app.rag.pipeline import KnowledgeBase
from app.rag.vector_store import VectorStore


def _doc(text, source_type="txt"):
    return Document("abc123", "t.txt", source_type, [Section(text)])


def test_chunks_respect_max_words():
    text = "\n\n".join(" ".join(f"w{i}_{j}" for j in range(60)) for i in range(10))
    chunks = chunk_document(_doc(text), max_words=100, overlap_words=10)
    assert len(chunks) > 1
    # a chunk may exceed max by at most the overlap prefix
    assert all(len(c.text.split()) <= 110 for c in chunks)


def test_overlap_carries_tail_words():
    paras = [" ".join(f"a{i}" for i in range(80)), " ".join(f"b{i}" for i in range(80))]
    chunks = chunk_document(_doc("\n\n".join(paras)), max_words=100, overlap_words=5)
    assert len(chunks) == 2
    assert chunks[1].text.startswith("a75 a76 a77 a78 a79")


def test_csv_rows_never_split(samples):
    doc = load_document(samples / "tasks.csv")
    chunks = chunk_document(doc, max_words=15, overlap_words=0)
    joined = "\n".join(c.text for c in chunks)
    for s in doc.sections:
        assert s.text in joined
    assert len(chunks) > 1


def test_bad_params_rejected():
    with pytest.raises(ValueError):
        chunk_document(_doc("hello"), max_words=10, overlap_words=10)


def test_end_to_end_retrieval(samples):
    kb = KnowledgeBase("demo")
    for name in ["proposal.pdf", "srs.docx", "meeting_notes.txt", "tasks.csv"]:
        r = kb.ingest_file(samples / name)
        assert r.chunks_indexed >= 1
    assert len(kb.documents()) == 4

    hits = kb.retrieve("SMTP relay approval pending", k=3)
    assert hits and any("SMTP" in h["text"] for h in hits)

    hits = kb.retrieve("who is assigned to the deployment pipeline", k=3)
    assert any("deployment" in h["text"].lower() for h in hits)
    assert {"filename", "source_type", "chunk_index"} <= set(hits[0]["metadata"])


def test_reingest_is_idempotent(samples):
    kb = KnowledgeBase("demo")
    kb.ingest_file(samples / "tasks.csv")
    n = kb.store.count()
    kb.ingest_file(samples / "tasks.csv")
    assert kb.store.count() == n


def test_changed_file_replaces_older_version(tmp_path):
    kb = KnowledgeBase("versioned")
    path = tmp_path / "document.txt"
    path.write_text("first version", encoding="utf-8")
    kb.ingest_file(path, original_name="requirements.txt")

    path.write_text("changed version", encoding="utf-8")
    result = kb.ingest_file(path, original_name="requirements.txt")

    assert len(kb.documents()) == 1
    assert kb.documents()[0]["doc_id"] == result.doc_id
    assert kb.store.count() == 1
    assert "Replaced 1 older version(s) of requirements.txt" in result.warnings


def test_retrieve_deduplicates_same_filename_and_collapsed_text(tmp_path):
    kb = KnowledgeBase("retrieval-dedupe")
    path = tmp_path / "document.txt"
    path.write_text("unique needle for retrieval", encoding="utf-8")
    kb.ingest_file(path, original_name="same.txt")
    original = kb.retrieve("unique needle", k=5)[0]

    duplicate = Chunk(
        chunk_id="older_version_0000", doc_id="older_version", filename="same.txt",
        source_type="txt", index=0, text=original["text"].replace(" ", "  "),
    )
    kb.store.add_chunks([duplicate], get_embedder().embed([duplicate.text]))

    results = kb.retrieve("unique needle", k=5)
    keys = {(hit["metadata"]["filename"], " ".join(hit["text"].split())) for hit in results}
    assert len(results) == 1
    assert len(keys) == 1


def test_projects_are_isolated(samples):
    KnowledgeBase("a").ingest_file(samples / "tasks.csv")
    assert KnowledgeBase("b").retrieve("Events API") == []


def test_delete_document(samples):
    kb = KnowledgeBase("demo")
    r = kb.ingest_file(samples / "tasks.csv")
    kb.remove_document(r.doc_id)
    assert kb.store.count() == 0


def test_first_requests_can_open_the_database_together():
    start = threading.Barrier(4)

    def open_store(_):
        start.wait()
        return VectorStore("startup").all_chunks()

    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(open_store, range(4))) == [[]] * 4
