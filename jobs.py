"""AI runs in background threads, so a page can be left or refreshed while the agents work."""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field

import projects
from app.agents.documentation_agent import DocumentationAgent
from app.agents.llm import AgentError
from app.agents.runner import AGENT_NAMES, run_agents
from app.agents.schemas import ScopeResult
from app.agents.task_rows import task_rows
from app.config import get_settings
from app.insights import fingerprint
from app.rag.pipeline import KnowledgeBase

AGENT_LABELS = {"scope": "Scope & deliverables", "risks": "Risks & forecast", "blockers": "Blockers & actions"}


@dataclass
class Job:
    title: str
    steps: list[str]
    step: int = 0
    state: str = "running"          # running | done | failed
    error: str = ""
    started: float = field(default_factory=time.monotonic)


_jobs: dict[str, Job] = {}
_lock = threading.Lock()


def current(project_id: str) -> Job | None:
    return _jobs.get(project_id)


def running(project_id: str) -> bool:
    job = current(project_id)
    return job is not None and job.state == "running"


def clear(project_id: str) -> None:
    with _lock:
        if not running(project_id):
            _jobs.pop(project_id, None)


def _start(project_id: str, job: Job, work) -> bool:
    """One run per project at a time: two would compete for the same provider limit."""
    with _lock:
        if running(project_id):
            return False
        _jobs[project_id] = job

    def run() -> None:
        try:
            work(job)
            job.state = "done"
        except AgentError as exc:
            job.error, job.state = str(exc), "failed"
        except Exception:
            logging.getLogger(__name__).exception("Background run failed")
            job.error, job.state = "Something went wrong during this run. Please try again.", "failed"

    threading.Thread(target=run, daemon=True).start()
    return True


def start_analysis(project_id: str, llm, which: str = "all") -> bool:
    """Run one agent, or all of them. After a failure, "all" continues with the agents still missing."""
    kb = KnowledgeBase(project_id)
    documents = kb.documents()
    saved = projects.saved_results(project_id)
    analysis = dict(saved["analysis"]) if saved.get("fingerprint") == fingerprint(documents) else {}
    if which == "all":
        names = [name for name in AGENT_NAMES if name not in analysis] or list(AGENT_NAMES)
    else:
        names = [which]

    def work(job: Job) -> None:
        rows = task_rows(kb.chunks())
        for number, name in enumerate(names):
            job.step = number
            if number:
                time.sleep(get_settings().insights_agent_pause_seconds)
            scope = ScopeResult.model_validate(analysis["scope"]) if "scope" in analysis else None
            analysis.update(run_agents(kb, llm, which=name, scope=scope))
            projects.save_results(project_id, documents, analysis, llm.model, rows)

    return _start(project_id, Job("Analysing your documents", [AGENT_LABELS[name] for name in names]), work)


def start_drafts(project_id: str, llm) -> bool:
    kb = KnowledgeBase(project_id)
    documents = kb.documents()

    def work(job: Job) -> None:
        projects.save_drafts(project_id, documents, DocumentationAgent(kb, llm).run().model_dump())

    return _start(project_id, Job("Writing your drafts", ["User stories, risks and actions"]), work)
