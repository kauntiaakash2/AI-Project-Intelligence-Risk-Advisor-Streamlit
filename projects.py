"""Projects on disk: their details, original files, saved results and backups.

Every visitor works in a workspace, identified by a random code. A project ID contains its
workspace code, so nobody can open a project without knowing that code.
"""
from __future__ import annotations

import io
import json
import re
import secrets
import shutil
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

from app.agents.runner import AGENT_NAMES
from app.agents.schemas import BlockerResult, DocumentationResult, RiskResult, ScopeResult
from app.agents.task_rows import TaskRow, task_rows
from app.config import SUPPORTED_EXTENSIONS, get_settings
from app.ingestion.loader import load_document
from app.ingestion.parsers import IngestionError
from app.insights import fingerprint, save_analysis, snapshot_path
from app.models import IngestResult
from app.rag import vector_store
from app.rag.pipeline import KnowledgeBase

SAMPLES = Path(__file__).resolve().parent / "sample_docs"
SAMPLE_PROJECTS = {
    "Campus Event Manager": (SAMPLES, "A student events app: proposal, requirements, meeting notes and task list.",
                             ("proposal.pdf", "srs.docx", "meeting_notes.txt", "tasks.csv")),
    "Clinic Booking Portal": (SAMPLES / "clinic", "A larger project with a 120-row task list.",
                              ("clinic_proposal.pdf", "clinic_requirements.docx", "review_notes.txt",
                               "clinic_tasks.csv")),
}
RESULT_MODELS = {"scope": ScopeResult, "risks": RiskResult, "blockers": BlockerResult}
MAX_NAME, MAX_DESCRIPTION = 60, 500
BACKUP_MAX_FILES, BACKUP_MAX_BYTES = 200, 150 * 1024 * 1024
_WORKSPACE = re.compile(r"[0-9a-f]{24}\Z")
_PROJECT = re.compile(r"w[0-9a-f]{24}_[0-9a-f]{8}\Z")


def new_workspace() -> str:
    return secrets.token_hex(12)


def valid_workspace(code: str | None) -> bool:
    return bool(code and _WORKSPACE.match(code))


def _folder(project_id: str) -> Path:
    if not _PROJECT.match(project_id):
        raise ValueError("Unknown project.")
    return Path(get_settings().upload_dir) / project_id


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as file:
        json.dump(value, file)
    Path(file.name).replace(path)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


# ----- project details -----
def _clean_details(name: str, description: str) -> dict:
    name = " ".join(name.split())
    if not name:
        raise ValueError("Give the project a name.")
    return {"name": name[:MAX_NAME], "description": description.strip()[:MAX_DESCRIPTION]}


def create(workspace: str, name: str, description: str = "") -> dict:
    if not valid_workspace(workspace):
        raise ValueError("Unknown workspace.")
    project = {"id": f"w{workspace}_{secrets.token_hex(4)}", **_clean_details(name, description), "created": _now()}
    _write_json(_folder(project["id"]) / "project.json", project)
    return project


def list_projects(workspace: str) -> list[dict]:
    if not valid_workspace(workspace):
        return []
    paths = Path(get_settings().upload_dir).glob(f"w{workspace}_*/project.json")
    return sorted((_read_json(path) for path in paths), key=lambda project: project["created"])


def rename(project_id: str, name: str, description: str) -> None:
    path = _folder(project_id) / "project.json"
    _write_json(path, {**_read_json(path), **_clean_details(name, description)})


def delete(project_id: str) -> None:
    folder = _folder(project_id)
    KnowledgeBase(project_id)                                  # makes sure there is a collection to delete
    vector_store._client(get_settings().chroma_path).delete_collection(vector_store._collection_name(project_id))
    shutil.rmtree(snapshot_path(project_id).parent, ignore_errors=True)
    shutil.rmtree(folder, ignore_errors=True)


# ----- files -----
def file_path(project_id: str, document: dict) -> Path:
    return _folder(project_id) / "files" / (document["doc_id"] + Path(document["filename"]).suffix.lower())


def _tidy_files(project_id: str, documents: list[dict]) -> None:
    wanted = {file_path(project_id, document).name for document in documents}
    for path in (_folder(project_id) / "files").glob("*"):
        if path.name not in wanted:
            path.unlink(missing_ok=True)


def clean_filename(name: str) -> str:
    name = re.sub(r"[\x00-\x1f\x7f]", "", name.replace("\\", "/").rsplit("/", 1)[-1]).strip()
    path = Path(name)
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise IngestionError(f"Unsupported file type '{path.suffix}'. Use PDF, DOCX, CSV, TXT or MD.")
    return path.stem[:100] + path.suffix


def add_file(project_id: str, name: str, data: bytes, batch: str | None = None) -> IngestResult:
    """Index a file and keep the original. A file with the same name replaces the older one."""
    name = clean_filename(name)
    limit = get_settings().max_upload_mb
    if len(data) > limit * 1024 * 1024:
        raise IngestionError(f"File exceeds the {limit} MB limit.")
    files = _folder(project_id) / "files"
    files.mkdir(parents=True, exist_ok=True)
    saved = files / f"{uuid.uuid4().hex}{Path(name).suffix.lower()}"
    saved.write_bytes(data)
    kb = KnowledgeBase(project_id)
    try:
        result = kb.ingest_file(saved, original_name=name, batch=batch)
        saved.replace(files / (result.doc_id + saved.suffix))
    finally:
        saved.unlink(missing_ok=True)
    _tidy_files(project_id, kb.documents())
    return result


def remove_file(project_id: str, doc_id: str) -> None:
    kb = KnowledgeBase(project_id)
    kb.remove_document(doc_id)
    _tidy_files(project_id, kb.documents())


def file_text(project_id: str, document: dict) -> str:
    """The text the app read from a file, for turning a PDF or Word file into an editable note."""
    return load_document(file_path(project_id, document), document["filename"]).text


# ----- results -----
def saved_results(project_id: str) -> dict:
    """Findings per agent. They may cover only some agents, unlike the dashboard snapshot."""
    return _read_json(_folder(project_id) / "results.json")


def save_results(project_id: str, documents: list[dict], analysis: dict, model: str,
                 rows: list[TaskRow], timestamp: str | None = None) -> None:
    _write_json(_folder(project_id) / "results.json",
                {"fingerprint": fingerprint(documents), "analysis": analysis, "model": model,
                 "timestamp": timestamp or _now()})
    if all(agent in analysis for agent in AGENT_NAMES):
        save_analysis(project_id, documents, analysis, SimpleNamespace(model=model), rows)
        if timestamp:
            path = snapshot_path(project_id)
            _write_json(path, {**_read_json(path), "timestamp": timestamp})


def snapshot_rows(project_id: str) -> list[TaskRow]:
    """The task list the dashboard's analysis was made from."""
    return [TaskRow(**row) for row in _read_json(snapshot_path(project_id)).get("task_rows", [])]


def saved_drafts(project_id: str) -> dict:
    return _read_json(_folder(project_id) / "drafts.json")


def save_drafts(project_id: str, documents: list[dict], drafts: dict) -> None:
    _write_json(_folder(project_id) / "drafts.json", {"fingerprint": fingerprint(documents), "drafts": drafts})


# ----- samples and backups -----
def add_sample(workspace: str, name: str) -> dict:
    """A sample project with results recorded from a real run, so the app can be explored without a key."""
    folder, description, filenames = SAMPLE_PROJECTS[name]
    project = create(workspace, name, description)
    batch = str(uuid.uuid4())
    for filename in filenames:
        add_file(project["id"], filename, (folder / filename).read_bytes(), batch)
    recorded = _read_json(folder / "saved_results.json")
    kb = KnowledgeBase(project["id"])
    save_results(project["id"], kb.documents(), recorded["analysis"], recorded["model"],
                 task_rows(kb.chunks()), recorded["recorded"])
    return project


def export_backup(project: dict) -> bytes:
    """A ZIP of the project's files, plus its results when they match those files."""
    documents = KnowledgeBase(project["id"]).documents()
    current = fingerprint(documents)
    manifest = {"version": 1, "name": project["name"], "description": project["description"], "files": []}
    results, drafts = saved_results(project["id"]), saved_drafts(project["id"])
    if results.get("fingerprint") == current:
        manifest["results"] = {key: results[key] for key in ("analysis", "model", "timestamp")}
    if drafts.get("fingerprint") == current:
        manifest["drafts"] = drafts["drafts"]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for number, document in enumerate(documents, start=1):
            path = f"files/{number:03d}-{document['filename']}"
            archive.write(file_path(project["id"], document), path)
            manifest["files"].append({"path": path, "filename": document["filename"],
                                      "initial": document["upload_kind"] == "initial"})
        archive.writestr("project.json", json.dumps(manifest, indent=1))
    return buffer.getvalue()


def import_backup(workspace: str, data: bytes) -> dict:
    """Restore a backup as a new project. Files are indexed again and saved results are checked."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
        entries = {info.filename: info for info in archive.infolist()}
        if len(entries) > BACKUP_MAX_FILES or sum(i.file_size for i in entries.values()) > BACKUP_MAX_BYTES:
            raise ValueError("This backup is too large to restore.")
        manifest = json.loads(archive.read("project.json"))
        files = [(str(item["filename"]), archive.read(entries[item["path"]]), bool(item.get("initial")))
                 for item in manifest["files"]]
        name, description = str(manifest["name"]), str(manifest.get("description", ""))
        results = manifest.get("results")
        if results:
            datetime.fromisoformat(results["timestamp"])
            results = {"model": str(results["model"]), "timestamp": results["timestamp"],
                       "analysis": {agent: RESULT_MODELS[agent].model_validate(found).model_dump()
                                    for agent, found in results["analysis"].items()}}
        drafts = DocumentationResult.model_validate(manifest["drafts"]).model_dump() if manifest.get("drafts") else None
    except (zipfile.BadZipFile, KeyError, TypeError, AttributeError, RuntimeError, NotImplementedError,
            json.JSONDecodeError) as exc:
        raise ValueError("This is not a project backup from this app.") from exc

    project = create(workspace, name, description)
    try:
        batch = str(uuid.uuid4())
        for filename, content, initial in sorted(files, key=lambda file: not file[2]):
            add_file(project["id"], filename, content, batch if initial else None)
    except IngestionError as exc:
        delete(project["id"])
        raise ValueError(f"The backup has a file that cannot be read. {exc}") from exc
    kb = KnowledgeBase(project["id"])
    documents = kb.documents()
    if results:
        save_results(project["id"], documents, results["analysis"], results["model"],
                     task_rows(kb.chunks()), results["timestamp"])
    if drafts:
        save_drafts(project["id"], documents, drafts)
    return project
