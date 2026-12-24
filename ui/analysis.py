"""The pages that show AI results: Dashboard, Agents, Drafts, Health and Chat."""
from __future__ import annotations

import datetime as dt
from html import escape

import pandas as pd
import streamlit as st

import jobs
import projects
from app.agents.assistant import answer_question
from app.agents.health import open_tasks, supporting_measures
from app.agents.llm import AgentError
from app.agents.runner import AGENT_NAMES
from app.insights import dashboard as load_dashboard, fingerprint
from app.rag.pipeline import KnowledgeBase
from ui import charts
from ui.common import (agent_findings, ai_settings, coverage_note, current_project, describe_action, describe_risk,
                       finding_list, finding_tabs, level_of, llm, no_files_note, page_header, ready_for_ai, show_run,
                       verified, when)

PROBLEMS = {"blocked": "Blocked", "overdue": "Overdue", "due_soon": "Due in 14 days", "no_owner": "No owner"}


def _run_button(label: str, start, key: str, **options) -> None:
    project_id = st.session_state.project
    if st.button(label, key=key, disabled=jobs.running(project_id) or not ai_settings()["key"], **options):
        start()
        st.rerun()


def _outdated(changes: dict | None = None) -> None:
    detail = "".join(f" {kind.capitalize()}: {', '.join(names)}." for kind, names in (changes or {}).items() if names)
    st.warning("These results are outdated because the files have changed since this run.", icon=":material/history:")
    if detail:
        st.text(detail.strip())


# ----- Dashboard -----
def dashboard() -> None:
    project = current_project()
    page_header(project["name"], "Health scores, the biggest risks and what needs doing next.")
    show_run(project["id"])
    kb = KnowledgeBase(project["id"])
    data = load_dashboard(kb)
    if not data["document_count"]:
        return no_files_note()
    note = f"{data['document_count']} file{'' if data['document_count'] == 1 else 's'}"
    if data["analysis"]:
        note += f" · Last analysis {when(data['timestamp'])} · {data['model']}"
    left, right = st.columns([3, 1], vertical_alignment="center")
    left.caption(note)
    with right:
        _run_button("Update insights" if data["analysis"] else "Run analysis",
                    lambda: jobs.start_analysis(project["id"], llm()), "update", type="primary", width="stretch",
                    icon=":material/refresh:")
    if not data["analysis"]:
        if ready_for_ai():
            st.info("Run the analysis to see health scores, risks and actions here.", icon=":material/insights:")
        return
    if data["stale"]:
        _outdated(data["changes"])

    health, analysis = data["health"], data["analysis"]
    dimensions = health["dimensions"] or {}
    columns = st.columns(4)
    cards = [("Overall health", health["score"], f"Confidence: {health['confidence']}")] + [
        (label, (dimensions.get(key) or {}).get("score"), (dimensions.get(key) or {}).get("reason") or
         f"Planning target: {health['target']}") for key, label in charts.LABELS.items()]
    for column, (label, score, detail) in zip(columns, cards):
        column.metric(label, "No score" if score is None else f"{score}/100", border=True, help=detail,
                      delta=None if score is None else f"{score - health['target']:+d} vs target")
    if health["score"] is None:
        st.caption(health["method"])

    scope, risks, blockers = (analysis[name] for name in AGENT_NAMES)
    left, right = st.columns(2)
    with left.container(border=True, height="stretch"):
        st.subheader("Verified findings", anchor=False)
        counts = [("Scope", sum(len(verified(scope[f])) for f in ("goals", "milestones", "deliverables", "responsibilities")), charts.GREEN),
                  ("Risks", len(verified(risks["risks"])), charts.CORAL),
                  ("Open work", sum(len(verified(blockers[f])) for f in ("blockers", "pending_decisions", "action_items")), charts.LILAC)]
        total = sum(count for _, count, _ in counts)
        if total:
            charts.donut("findings", [(label, count, colour, f"{count} of {total} findings") for label, count, colour in counts],
                         str(total), "Verified findings")
        else:
            st.caption("No verified findings yet.")
    with right.container(border=True, height="stretch"):
        st.subheader("Open work", anchor=False)
        charts.bars("work", [(label, len(verified(blockers[field])), str(len(verified(blockers[field])))) for label, field in
                             (("Blockers", "blockers"), ("Decisions", "pending_decisions"), ("Actions", "action_items"))],
                    "Open work", charts.LILAC)
        actions = verified(blockers["action_items"])
        owned = sum(bool(item.get("owner")) for item in actions)
        st.caption(f"{owned} of {len(actions)} actions have an owner.")

    left, right = st.columns(2)
    ranked = sorted(verified(risks["risks"]), key=lambda item: ("high", "medium", "low").index(level_of(item)))
    with left.container(border=True, height="stretch"):
        st.subheader("Top risks", anchor=False)
        finding_list("Top risks", ranked[:5], describe_risk)
    with right.container(border=True, height="stretch"):
        st.subheader("Actions", anchor=False)
        finding_list("Actions", actions, describe_action)


# ----- Agents -----
AGENT_NOTES = {"scope": "Goals, milestones, deliverables and who does what.",
               "risks": "What could delay delivery, and how serious it is.",
               "blockers": "Stuck work, open decisions and next actions."}


def agents() -> None:
    project = current_project()
    page_header("Agents", "Run all three together or one at a time. Every finding carries a quote from your files.")
    show_run(project["id"])
    documents = KnowledgeBase(project["id"]).documents()
    if not documents:
        return no_files_note()
    ready_for_ai()
    _run_button("Run all three agents", lambda: jobs.start_analysis(project["id"], llm()), "run_all",
                type="primary", icon=":material/play_arrow:")
    saved = projects.saved_results(project["id"])
    analysis = saved.get("analysis", {})
    for column, name in zip(st.columns(3), AGENT_NAMES):
        with column.container(border=True, height="stretch"):
            found = analysis.get(name)
            items = [item for value in (found or {}).values() if isinstance(value, list)
                     for item in value if isinstance(item, dict)]
            st.markdown(f"**{jobs.AGENT_LABELS[name]}**")
            st.caption(AGENT_NOTES[name])
            st.markdown(f"{len(verified(items))} verified of {len(items)} findings" if found else "Not run yet")
            _run_button("Run again" if found else "Run", lambda name=name: jobs.start_analysis(project["id"], llm(), name),
                        f"run_{name}", width="stretch")
    if not analysis:
        return
    st.subheader("Findings", anchor=False)
    st.caption(f"{when(saved['timestamp'])} · {saved['model']}")
    if saved["fingerprint"] != fingerprint(documents):
        _outdated()
    for name in AGENT_NAMES:
        if name in analysis:
            with st.expander(jobs.AGENT_LABELS[name], expanded=name == next(iter(analysis)), key=f"open_{name}"):
                agent_findings(name, analysis[name])


# ----- Drafts -----
DRAFTS = {
    "user_stories": ("User stories", "story", lambda i: (i["story"], [f"Acceptance: {c}" for c in i["acceptance_criteria"]], i, None)),
    "risk_register": ("Risk register", "risk", lambda i: (i["risk"], [
        f"Impact: {i.get('impact') or 'Not stated'}", f"Mitigation: {i.get('mitigation') or 'Not stated'}",
        f"Owner: {i.get('owner') or 'Unassigned'}"], i, None)),
    "action_items": ("Action list", "task", describe_action),
}


def draft_markdown(project_name: str, kind: str, items: list[dict]) -> str:
    label, title, describe = DRAFTS[kind]
    lines = [f"# {label}", "", f"Project: {project_name}", "", "Draft generated from uploaded project files. Review before use.", ""]
    for number, item in enumerate(items, start=1):
        lines += [f"## {number}. {item[title]}", "", *(f"- {fact}" for fact in describe(item)[1] if fact),
                  f"- Evidence status: {'Verified' if item['verified'] else 'Unconfirmed'}",
                  f"- Source: {item['source'] or 'unknown'}", f"- Evidence: “{item['evidence']}”", ""]
    return "\n".join(lines if items else [*lines, "No items were generated for this section."])


def drafts() -> None:
    project = current_project()
    page_header("Drafts", "User stories, a risk register and an action list, written from your files.")
    show_run(project["id"])
    documents = KnowledgeBase(project["id"]).documents()
    if not documents:
        return no_files_note()
    ready_for_ai()
    saved = projects.saved_drafts(project["id"])
    _run_button("Write new drafts" if saved else "Write drafts", lambda: jobs.start_drafts(project["id"], llm()), "write",
                type="primary", icon=":material/edit_note:")
    if not saved:
        return
    if saved["fingerprint"] != fingerprint(documents):
        _outdated()
    found = saved["drafts"]
    finding_tabs("Drafts", [(label, found[kind], describe) for kind, (label, _, describe) in DRAFTS.items()], found["not_found"])
    coverage_note(found)
    with st.container(horizontal=True):
        for kind, (label, _, _) in DRAFTS.items():
            st.download_button(f"Download {label.lower()}", draft_markdown(project["name"], kind, found[kind]),
                               f"{kind.replace('_', '-')}.md", "text/markdown", icon=":material/download:", on_click="ignore")


# ----- Health -----
def _heat_map(tasks: list[dict]) -> None:
    views = [(label, key) for label, key in (("Workstream", "workstream"), ("Owner", "owner")) if any(t[key] for t in tasks)]
    if not views:
        return
    with st.container(border=True):
        st.subheader("Where the open work is", anchor=False)
        st.caption(f"{len(tasks)} open tasks from your task list. Select a number to see its tasks.")
        labels = dict(views)
        label = st.segmented_control("Group tasks by", list(labels), default=views[0][0], required=True, key="heat_view") \
            if len(views) > 1 else views[0][0]
        key = labels[label]
        groups: dict[str, list[dict]] = {}
        for task in tasks:
            groups.setdefault(task[key] or "Not stated", []).append(task)
        ranked = sorted(groups.items(), key=lambda group: (-len(group[1]), group[0]))
        columns = {"open": "Open", **{k: v for k, v in PROBLEMS.items()
                                      if k != "no_owner" or (key != "owner" and any(t["owner"] for t in tasks))}}

        def matching(items: list[dict], column: str) -> list[dict]:
            return [task for task in items if column == "open" or column in task["problems"]]

        table = pd.DataFrame([[len(matching(items, column)) for column in columns] for _, items in ranked],
                             index=pd.Index([name for name, _ in ranked], name=label), columns=list(columns.values()))
        shades = ((7, "#c2553f"), (4, "#8f4434"), (2, "#5c332c"), (1, "#362623"))
        styled = table.style.map(lambda count: next((f"background-color: {colour}; color: #fff" for least, colour in shades
                                                     if count >= least), "color: #8a8fa3"))
        chosen = st.dataframe(styled, key=f"heat_{key}", on_select="rerun", selection_mode="single-cell",
                              alt="Open tasks by " + label.lower())
        cells = chosen.selection.cells
        if cells:
            row, column = cells[0]
            column = next(k for k, v in columns.items() if v == column) if column in columns.values() else "open"
            name, items = ranked[row]
            found = matching(items, column)
            st.markdown(f"**{len(found)} {columns[column].lower()}**")
            st.text(name)
            st.dataframe(pd.DataFrame([{"ID": t["id"], "Task": t["name"], "Owner": t["owner"], "Due": t["due"],
                                        "Problems": ", ".join(PROBLEMS[p] for p in t["problems"])} for t in found]),
                         hide_index=True, alt="Selected tasks")


def _planning(analysis: dict) -> None:
    empty = {"", "unassigned", "unknown", "not stated", "tbd", "n/a"}
    milestones, actions, stuck = (verified(analysis[agent][field]) for agent, field in
                                  (("scope", "milestones"), ("blockers", "action_items"), ("blockers", "blockers")))
    rows = []
    for label, items, field in (("Milestones with dates", milestones, "due_date"), ("Actions with owners", actions, "owner"),
                                ("Actions with dates", actions, "due_date"), ("Blockers with owners", stuck, "owner")):
        count = sum((item.get(field) or "").strip().lower() not in empty for item in items)
        rows.append((label, 100 * count / len(items) if items else 0, f"{count} of {len(items)}" if items else "None"))
    charts.bars("planning", rows, "Delivery planning", charts.GREEN, 100)


def health() -> None:
    project = current_project()
    page_header("Health", "How clear the scope is, how the timeline looks and how much is blocked.")
    show_run(project["id"])
    kb = KnowledgeBase(project["id"])
    data = load_dashboard(kb)
    if not data["document_count"]:
        return no_files_note()
    can_run = bool(data["analysis"]) or ready_for_ai()
    _run_button("Calculate again" if data["analysis"] else "Calculate health",
                lambda: jobs.start_analysis(project["id"], llm()), "calculate", type="primary", icon=":material/monitor_heart:")
    if not data["analysis"]:
        if can_run:
            st.info("Calculating health runs all three agents, then scores the verified findings.", icon=":material/info:")
        return
    if data["stale"]:
        _outdated(data["changes"])
    result, analysis = data["health"], data["analysis"]
    rows, today = projects.snapshot_rows(project["id"]), dt.date.today()
    if result["dimensions"] is None:
        st.info(result["method"], icon=":material/info:")
        return

    left, right = st.columns([5, 4])
    with left.container(border=True, height="stretch"):
        st.subheader("Health profile", anchor=False)
        charts.radar("radar", result, supporting_measures(analysis, rows, today))
    with right.container(border=True, height="stretch"):
        st.subheader("Score breakdown", anchor=False)
        if result["score"] is None:
            st.caption(result["method"])
        else:
            colours = (charts.GREEN, charts.BLUE, charts.LILAC)
            parts = [(charts.LABELS[key], round(dim["score"] / 3, 1), colour, "<br>".join(map(escape, charts.score_steps(key, dim))))
                     for (key, dim), colour in zip(result["dimensions"].items(), colours)]
            lost = round(max(0, 100 - sum(part[1] for part in parts)), 1)
            charts.donut("score", [*parts, ("Not earned", lost, charts.GREY, "Points lost across the three areas")],
                         str(result["score"]), "Score breakdown")
            st.caption(f"Confidence: {result['confidence']}. Each area is worth a third of the score.", help=result["method"])
    for column, (key, dim) in zip(st.columns(3), result["dimensions"].items()):
        with column.container(border=True, height="stretch"):
            score = "No score" if dim["score"] is None else f"{dim['score']}/100"
            st.metric(charts.LABELS[key], score, delta=None if dim["gap"] is None else f"{dim['gap']:+d} vs target")
            if dim["score"] is not None:
                for step in charts.score_steps(key, dim):
                    st.caption(step)
            if dim["reason"]:
                st.caption(dim["reason"])
    _heat_map(open_tasks(rows, today))
    left, right = st.columns(2)
    with left.container(border=True, height="stretch"):
        st.subheader("Delivery planning", anchor=False)
        st.caption("How many verified items have a date or an owner.")
        _planning(analysis)
    with right.container(border=True, height="stretch"):
        st.subheader("Findings by file", anchor=False)
        st.caption("Verified findings traced back to each file.")
        counts: dict[str, int] = {}
        for name in AGENT_NAMES:
            for items in analysis[name].values():
                for item in verified(items) if isinstance(items, list) and items and isinstance(items[0], dict) else []:
                    counts[item["source"]] = counts.get(item["source"], 0) + 1
        if counts:
            charts.bars("sources", [(escape(name if len(name) < 30 else name[:28] + "…"), count, str(count))
                                    for name, count in sorted(counts.items(), key=lambda pair: -pair[1])[:12]], "Findings by file")
        else:
            st.caption("No verified findings yet.")


# ----- Chat -----
QUESTIONS = ("What are our biggest risks?", "Which decisions are still pending?", "What is due next?")


def _show_turn(turn: dict) -> None:
    with st.chat_message("user"):
        st.text(turn["question"])
    with st.chat_message("assistant"):
        st.text(turn["answer"])
        if turn["citations"]:
            with st.expander(f"Quotes from your files ({len(turn['citations'])})"):
                st.html("".join(f'<div class="pi-body" style="padding:0"><blockquote>“{escape(c["evidence"])}”<cite>Source: '
                                f'{escape(c["source"])}</cite></blockquote></div>' for c in turn["citations"]))
        if turn["dropped_claims"]:
            count = turn["dropped_claims"]
            st.caption(f"{count} statement{'' if count == 1 else 's'} removed because the files did not support {'it' if count == 1 else 'them'}.")


def chat() -> None:
    project = current_project()
    page_header("Chat", "Ask about your project. Answers use only your files and show their quotes.")
    kb = KnowledgeBase(project["id"])
    if not kb.documents():
        return no_files_note()
    ready = ready_for_ai()
    turns = st.session_state.setdefault("chats", {}).setdefault(project["id"], [])
    for turn in turns:
        _show_turn(turn)
    question = st.chat_input("Ask about this project…", max_chars=1000, disabled=not ready)
    if not turns and not question:
        with st.container(horizontal=True):
            for text in QUESTIONS:
                if st.button(text, disabled=not ready):
                    question = text
    if question and question.strip():
        history = [message for turn in turns[-3:] for message in
                   ({"role": "user", "content": turn["question"]}, {"role": "assistant", "content": turn["answer"][:2000]})]
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"), st.spinner("Reading your files…"):
            try:
                turns.append({"question": question, **answer_question(kb, llm(), question, history)})
            except AgentError as exc:
                st.error("That question could not be answered.", icon=":material/error:")
                st.text(str(exc))
                return
        st.rerun()
    if turns and st.button("Clear chat", icon=":material/delete_sweep:"):
        turns.clear()
        st.rerun()
