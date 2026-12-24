"""Project dashboard snapshots, separate from the vector index."""
import json
from dataclasses import asdict
from datetime import datetime, timezone
from tempfile import NamedTemporaryFile
from pathlib import Path

from app.agents.health import score_project_health
from app.agents.task_rows import TaskRow, task_rows
from app.config import get_settings
from app.rag.vector_store import _collection_name


def snapshot_path(project_id):
    _collection_name(project_id)  # Enforce the same ID rules before constructing a path.
    return Path(get_settings().chroma_path).parent / "insights" / project_id / "analysis.json"


def fingerprint(documents):
    return sorted(doc["doc_id"] for doc in documents)


def save_analysis(project_id, documents, analysis, llm, rows=()):
    path = snapshot_path(project_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot = {"timestamp": datetime.now(timezone.utc).isoformat(),
                "model": getattr(llm, "model", "unrecorded"),
                "documents": documents, "fingerprint": fingerprint(documents),
                "analysis": analysis, "task_rows": [asdict(row) for row in rows]}
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temp = Path(file.name)
        try:
            json.dump(snapshot, file)
            file.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def changes(before, after):
    old = {d["filename"]: d["doc_id"] for d in before}
    new = {d["filename"]: d["doc_id"] for d in after}
    return {"added": sorted(new.keys() - old.keys()), "removed": sorted(old.keys() - new.keys()),
            "replaced": sorted(k for k in old.keys() & new.keys() if old[k] != new[k])}


def dashboard(kb):
    documents = kb.documents()
    path = snapshot_path(kb.project_id)
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    analysis = saved.get("analysis")
    # The score belongs to the saved analysis, so use the task list it was made from.
    rows = [TaskRow(**row) for row in saved["task_rows"]] if "task_rows" in saved else task_rows(kb.chunks())
    delta = changes(saved.get("documents", documents), documents)
    return {
        "document_count": len(documents),
        "timestamp": saved.get("timestamp"),
        "model": saved.get("model"),
        "analysis": analysis,
        "health": score_project_health(analysis, rows) if analysis else None,
        "changes": delta,
        "stale": bool(saved) and (fingerprint(documents) != saved["fingerprint"] or any(delta.values())),
    }
