import pytest

from app.ingestion.loader import load_document
from app.ingestion.parsers import IngestionError


def test_pdf_parsed_with_page_numbers(samples):
    doc = load_document(samples / "proposal.pdf")
    assert doc.source_type == "pdf"
    assert doc.sections[0].page == 1
    assert "15 December" in doc.text


def test_docx_includes_table_and_headings(samples):
    doc = load_document(samples / "srs.docx")
    assert doc.source_type == "docx"
    assert "FR-2 | Students can register" in doc.text
    assert any(s.kind == "table" for s in doc.sections)
    assert "## 2. Constraints" in doc.text


def test_csv_rows_become_labelled_lines(samples):
    doc = load_document(samples / "tasks.csv")
    assert doc.metadata["row_count"] == 6
    first = doc.sections[1].text
    assert "Task: Events API" in first and "Owner: Riya" in first
    # empty cells (unassigned owner) stay visible as "(blank)"
    assert "Owner: (blank)" in doc.sections[3].text


def test_text_file(samples):
    doc = load_document(samples / "meeting_notes.txt")
    assert "Decision pending" in doc.text


def test_doc_id_is_stable(samples):
    assert load_document(samples / "tasks.csv").doc_id == load_document(samples / "tasks.csv").doc_id


def test_unsupported_type_rejected(tmp_path):
    f = tmp_path / "x.exe"
    f.write_bytes(b"abc")
    with pytest.raises(IngestionError, match="Unsupported"):
        load_document(f)


def test_empty_file_rejected(tmp_path):
    f = tmp_path / "empty.txt"
    f.write_bytes(b"")
    with pytest.raises(IngestionError, match="empty"):
        load_document(f)


def test_corrupt_pdf_rejected(tmp_path):
    f = tmp_path / "bad.pdf"
    f.write_bytes(b"not a real pdf")
    with pytest.raises(IngestionError):
        load_document(f)
