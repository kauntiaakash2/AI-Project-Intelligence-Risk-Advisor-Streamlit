"""Things every page shares: the visitor's workspace, the open project, the AI settings and run progress."""
from __future__ import annotations

import re
from datetime import datetime
from html import escape

import streamlit as st

import jobs
import projects
from app.agents.llm import GeminiClient, GroqClient
from app.config import get_settings

PROVIDERS = {"groq": ("Groq", GroqClient, "https://console.groq.com/keys"),
             "gemini": ("Gemini", GeminiClient, "https://aistudio.google.com/apikey")}
PAGES: dict[str, object] = {}          # filled by streamlit_app.py: name -> st.Page


def workspace() -> str:
    """The visitor's workspace code. It stays in the address, so a bookmark reopens the same projects."""
    if "workspace" not in st.session_state:
        code = st.query_params.get("workspace")
        st.session_state.workspace = code if projects.valid_workspace(code) else projects.new_workspace()
    st.query_params["workspace"] = st.session_state.workspace
    return st.session_state.workspace


def open_workspace(code: str) -> None:
    st.session_state.workspace = code
    st.session_state.pop("project", None)


def current_project() -> dict | None:
    items = {project["id"]: project for project in projects.list_projects(workspace())}
    if "project" not in st.session_state:                  # a new visit or a refresh: reopen the one in the address
        st.session_state.project = f"w{workspace()}_{st.query_params.get('project')}"
    if st.session_state.project not in items:
        st.session_state.project = next(reversed(items), None)
    project = items.get(st.session_state.project)
    if project:
        st.query_params["project"] = project["id"].rsplit("_", 1)[1]
    else:
        st.query_params.pop("project", None)
    return project


def open_project(project_id: str) -> None:
    st.session_state.project = project_id


def plain(text: str) -> str:
    """Show someone's text as they typed it where Streamlit would read Markdown."""
    return re.sub(r"([\\`*_\[\]$:<>#~|])", r"\\\1", text)


def page_header(title: str, text: str) -> None:
    st.title(plain(title), anchor=False)
    st.caption(text)


def no_files_note() -> None:
    with st.container(border=True):
        st.markdown("**This project has no files yet.** Upload some, or write a note or task list.")
        st.page_link(PAGES["workspace"], label="Add files", icon=":material/upload_file:")


def when(value: str | None) -> str:
    return datetime.fromisoformat(value).strftime("%d %b %Y, %H:%M UTC") if value else "Unknown time"


# ----- AI settings -----
def owner_settings() -> dict:
    """The key set by whoever deployed the app, if any."""
    settings = get_settings()
    provider = settings.llm_provider.strip().lower()
    provider = provider if provider in PROVIDERS else "groq"
    return {"provider": provider, "key": getattr(settings, f"{provider}_api_key").strip(),
            "model": getattr(settings, f"{provider}_model")}


def ai_settings() -> dict:
    """The visitor's own key comes first. It is kept in this session only and never written to disk."""
    return st.session_state.get("ai") or owner_settings()


def llm():
    choice = ai_settings()
    return PROVIDERS[choice["provider"]][1](choice["key"], choice["model"]) if choice["key"] else None


def ready_for_ai() -> bool:
    """Say what is missing before an AI button can work."""
    if ai_settings()["key"]:
        return True
    with st.container(border=True):
        st.markdown("**Add an AI key to run this.** Groq keys are free and take about a minute to create.")
        st.page_link(PAGES["settings"], label="Open AI settings", icon=":material/key:")
    return False


# ----- run progress -----
@st.fragment(run_every=2)
def _progress(project_id: str) -> None:
    job = jobs.current(project_id)
    if job is None or job.state != "running":
        st.rerun()
    with st.container(border=True):
        st.progress((job.step + .5) / len(job.steps),
                    text=f"**{job.title}:** {job.steps[job.step]} ({job.step + 1} of {len(job.steps)})")
        st.caption("This can take a few minutes on a free AI plan. You can open other pages while it runs.")


def show_run(project_id: str) -> None:
    job = jobs.current(project_id)
    if job is None:
        return
    if job.state == "running":
        _progress(project_id)
        return
    if job.state == "done":
        st.toast(f"{job.title}: finished", icon=":material/check_circle:")
        jobs.clear(project_id)
        return
    with st.container(border=True):
        st.error(f"{job.title} stopped at “{job.steps[job.step]}”.", icon=":material/error:")
        st.text(job.error)
        if len(job.steps) > 1:
            st.caption("Finished agents are saved. Run all agents again to continue from here.")
        if st.button("Dismiss", key="dismiss_run"):
            jobs.clear(project_id)
            st.rerun()


# ----- findings -----
LEVELS = {"high": "High", "medium": "Moderate", "low": "Low"}


def verified(items: list[dict] | None) -> list[dict]:
    return [item for item in items or [] if item.get("verified") is True]


def _row(group: str, title: str, facts: list, item: dict, level: str | None) -> str:
    facts = [str(fact) for fact in facts if fact]
    checked = item.get("verified") is True
    tone = level or ("verified" if checked else "review")
    source = item.get("source") or "unknown"
    badges = (f'<span class="pi-badge tone-{level}">{LEVELS[level]}</span>' if level else "") + \
        ("" if checked else '<span class="pi-badge tone-review">Unconfirmed</span>')
    quote = f"“{escape(item['evidence'])}”" if item.get("evidence") else "No quote returned"
    return (f'<details class="pi-item" name="{group}"><summary><span class="pi-icon tone-{tone}" aria-hidden="true">'
            f'{"!" if level or not checked else "✓"}</span><span class="pi-text"><strong>{escape(str(title))}</strong>'
            f'<small>{escape(" · ".join(facts) or "Source: " + source)}</small></span>{badges}</summary>'
            f'<div class="pi-body">{"".join(f"<p>{escape(fact)}</p>" for fact in facts)}'
            f'<blockquote>{quote}<cite>Source: {escape(source)} · {"Verified" if checked else "Unconfirmed"}</cite>'
            f'</blockquote></div></details>')


def finding_list(name: str, items: list[dict], describe, empty: str = "None reported.") -> None:
    """Compact rows in one scrolling box. Opening a row closes the one before it."""
    unconfirmed = len(items) - len(verified(items))
    st.caption(f"{len(items)} item{'' if len(items) == 1 else 's'}"
               + (f" · {unconfirmed} unconfirmed" if unconfirmed else "") + (" · Open one to see its quote" if items else ""))
    group = "pi-" + "".join(char if char.isalnum() else "-" for char in name.lower())
    rows = "".join(_row(group, *describe(item)) for item in items)
    st.html(f'<div class="pi-list" role="region" tabindex="0" aria-label="{escape(name)}">'
            f'{rows or f"<p class=pi-empty>{escape(empty)}</p>"}</div>')


def finding_tabs(name: str, groups: list[tuple], missing: list[str] | None = None) -> None:
    """Each group is (label, items, describe). The first group with something in it opens first."""
    labels = [f"{label} ({len(items)})" for label, items, _ in groups]
    if missing:
        labels.append(f"Not found ({len(missing)})")
    first = next((label for label, (_, items, _) in zip(labels, groups) if items), labels[0])
    tabs = st.tabs(labels, default=first)
    for tab, (label, items, describe) in zip(tabs, groups):
        with tab:
            finding_list(f"{name} {label}", items, describe)
    if missing:
        with tabs[-1]:
            st.html('<div class="pi-list" role="region" tabindex="0" aria-label="Not found in the documents">'
                    + "".join(f'<p class="pi-missing">{escape(text)}</p>' for text in missing) + "</div>")


def level_of(item: dict) -> str:
    return item.get("severity") if item.get("severity") in LEVELS else "medium"


def describe_risk(item: dict) -> tuple:
    return item["description"], [item.get("forecast") and f"Forecast: {item['forecast']}",
                                 item.get("suggested_mitigation") and f"Mitigation: {item['suggested_mitigation']}"], \
        item, level_of(item)


def describe_action(item: dict) -> tuple:
    return item["task"], [f"Owner: {item.get('owner') or 'Unassigned'}", f"Due: {item.get('due_date') or 'Not stated'}",
                          item.get("status") and f"Status: {item['status']}"], item, None


# agent -> [(label, field, describe)]
SECTIONS = {
    "scope": [
        ("Goals", "goals", lambda i: (i["description"], [], i, None)),
        ("Milestones", "milestones", lambda i: (i["name"], [f"Due: {i.get('due_date') or 'Not stated'}"], i, None)),
        ("Deliverables", "deliverables", lambda i: (i["name"], [i.get("description")], i, None)),
        ("Out of scope", "out_of_scope", lambda i: (i["description"], [], i, None)),
        ("Responsibilities", "responsibilities", lambda i: (i["person"], [i["role_or_task"]], i, None)),
    ],
    "risks": [("Risks", "risks", describe_risk)],
    "blockers": [
        ("Blockers", "blockers", lambda i: (i["description"], [
            i.get("affected_work") and f"Affected work: {i['affected_work']}",
            f"Owner: {i.get('owner') or 'Unassigned'}"], i, None)),
        ("Pending decisions", "pending_decisions", lambda i: (i["description"], [
            i.get("needs_input_from") and f"Needs input from: {i['needs_input_from']}"], i, None)),
        ("Action items", "action_items", describe_action),
    ],
}


def agent_findings(agent: str, found: dict) -> None:
    groups = [(label, found.get(field) or [], describe) for label, field, describe in SECTIONS[agent]]
    if agent == "risks":
        _, risks, describe = groups[0]
        groups = [("All risks", risks, describe)] + [
            (label, [item for item in risks if level_of(item) == level], describe) for level, label in LEVELS.items()]
    finding_tabs(jobs.AGENT_LABELS[agent], groups, found.get("not_found"))
    coverage_note(found)


def coverage_note(found: dict) -> None:
    coverage = found.get("coverage") or {}
    if coverage.get("partial"):
        st.caption(f"Only {coverage['chunks_used']} of {coverage['chunks_total']} document sections were read, "
                   "so some findings may be missing.",
                   help="Large projects can exceed the reading limit. Raise AGENT_MAX_BATCHES in the app's secrets to read more.")


STYLE = """<style>
.block-container { max-width: 1180px; padding-top: 3.2rem; }
h1 { letter-spacing: -.035em; } h2, h3 { letter-spacing: -.02em; }
.tone-high { background: #3b1d28; color: #ffa8ae; } .tone-medium, .tone-review { background: #382a18; color: #ffd388; }
.tone-low, .tone-verified { background: #0c352e; color: #7bf3cb; }
.pi-list { display: flex; flex-direction: column; gap: 8px; max-height: 440px; overflow-y: auto; padding: 8px;
  background: #ffffff08; border-radius: 14px; scrollbar-width: thin; scrollbar-color: #ffffff30 transparent; }
.pi-list:focus-visible, .pi-item > summary:focus-visible { outline: 2px solid #9cbaff; outline-offset: -2px; }
.pi-item { flex: none; background: #ffffff0a; border-radius: 10px; }
.pi-item > summary { display: flex; align-items: flex-start; gap: 12px; padding: 11px 12px; cursor: pointer;
  list-style: none; border-radius: 10px; }
.pi-item > summary::-webkit-details-marker { display: none; } .pi-item > summary:hover { background: #ffffff0c; }
.pi-icon { display: grid; place-items: center; flex: none; width: 32px; height: 32px; border-radius: 50%; font-weight: 700; }
.pi-text { flex: 1; min-width: 0; overflow-wrap: anywhere; }
.pi-text strong { display: block; font-size: .92rem; font-weight: 600; line-height: 1.4; }
.pi-text small { display: block; margin-top: 2px; color: #b9bdca; font-size: .81rem; }
.pi-item:not([open]) .pi-text small { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.pi-item[open] .pi-text small { display: none; }
.pi-badge { flex: none; padding: 2px 10px; border-radius: 99px; font-size: .74rem; font-weight: 600; }
.pi-body { padding: 0 14px 14px 56px; font-size: .88rem; overflow-wrap: anywhere; } .pi-body p { margin: 0 0 6px; }
.pi-body blockquote { margin: 8px 0 0; padding-left: 11px; border-left: 3px solid #799cff; color: #e0e1e6; }
.pi-body cite { display: block; margin-top: 4px; color: #b9bdca; font-size: .78rem; font-style: normal; }
.pi-empty, .pi-missing { margin: 0; padding: 12px; color: #c4c6cf; font-size: .88rem; }
.pi-missing { background: #ffffff0a; border-radius: 10px; }
@media (max-width: 640px) { .pi-item > summary { flex-wrap: wrap; } .pi-text { flex-basis: calc(100% - 46px); }
  .pi-badge { margin-left: 44px; } .pi-badge + .pi-badge { margin-left: 0; } .pi-body { padding-left: 14px; } }
</style>"""
