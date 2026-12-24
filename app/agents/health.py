"""Transparent project health heuristic based on verified agent findings."""
from __future__ import annotations

import datetime as dt
import re

from app.agents.task_rows import TaskRow, parse_date, rows_named

# A planning threshold authored for this app, not a measured industry average.
PLANNING_TARGET = 75
DUE_SOON_DAYS = 14

# Timeline and blocker health: points for the task list, then points for findings beyond it.
TASK_POINTS, NOTE_POINTS = 70, 30
# Each finding keeps this share of the points still left, so a few cannot wipe out the score.
RISK_KEEPS = {"high": 0.85, "medium": 0.92, "low": 0.97}
BLOCKER_KEEPS = {"blocker": 0.85, "decision": 0.95}
DIMENSION_KEYS = ("scope_clarity", "timeline_risk", "blockers")
DIMENSION_LABELS = {"scope_clarity": "Scope clarity", "timeline_risk": "Timeline health",
                    "blockers": "Blocker health"}
# "other" is scored so that an uncategorised risk cannot silently improve the result.
TIMELINE_CATEGORIES = {"schedule", "dependency", "resource", "other"}
CONFIDENCE = ("low", "medium", "high")


def _verified(items: list[dict]) -> list[dict]:
    return [item for item in items if item.get("verified") is True]


def _driver(item: dict) -> dict:
    return {
        "description": item.get("description") or item.get("name") or item.get("task") or "Finding",
        "source": item.get("source", ""),
        "evidence": item.get("evidence", ""),
    }


def _evidence_quality(analysis: dict, agent: str, items: list[dict], task_list: bool = False) -> dict:
    """Say whether an agent's findings can support a score, and how far to trust it."""
    verified = len(_verified(items))
    unverified = len(items) - verified
    coverage = (analysis.get(agent) or {}).get("coverage") or {}
    partial = bool(coverage.get("partial"))
    read = f"{coverage.get('chunks_used')} of {coverage.get('chunks_total')} document sections"
    quality = {"status": "scored", "reason": None, "unverified": unverified, "partial_coverage": partial}
    if agent not in analysis:
        problem = "the agent has not run."
    elif unverified and not verified:
        problem = f"none of its {unverified} finding(s) could be verified."
    elif partial and not verified and not task_list:      # a task list is always read in full
        problem = f"nothing was found, but only {read} were read."
    else:
        problem = None
    if problem:
        return {**quality, "status": "insufficient_evidence", "reason": problem, "confidence": "low"}
    if partial:
        return {**quality, "confidence": "low", "reason": f"Only {read} were read."}
    if unverified:
        return {**quality, "confidence": "low" if unverified >= verified else "medium",
                "reason": f"{unverified} finding(s) could not be verified and are not scored."}
    if not coverage:
        return {**quality, "confidence": "medium", "reason": "Reading coverage was not recorded."}
    return {**quality, "confidence": "high"}


def supporting_measures(analysis: dict, rows: list[TaskRow], today: dt.date) -> list[dict]:
    """Percentages shown on the radar for context. They never change the overall score."""
    measures = []

    def add(key: str, label: str, count: int, total: int, detail: str) -> None:
        measures.append({"key": key, "label": label, "score": round(100 * count / total), "count": count,
                         "total": total, "target": PLANNING_TARGET, "detail": detail})

    open_rows = [row for row in rows if not row.closed]
    if any(row.due for row in rows):
        if open_rows:
            dated = sum(bool(row.due) for row in open_rows)
            add("planned_dates", "Planned dates", dated, len(open_rows),
                f"{dated} of {len(open_rows)} open tasks have a due date")
        due = [row for row in rows if row.overdue(today)]
        if due:
            closed = sum(row.closed for row in due)
            add("due_work_closed", "Due work closed", closed, len(due),
                f"{closed} of {len(due)} tasks due before today are closed")
    finished = [(parse_date(row.completed or ""), parse_date(row.due or "")) for row in rows if row.closed]
    finished = [(done, due) for done, due in finished if done and due]
    if finished:
        on_time = sum(done <= due for done, due in finished)
        add("finished_on_time", "Finished on time", on_time, len(finished),
            f"{on_time} of {len(finished)} finished tasks met their due date")
    with_owner_column = [row for row in open_rows if row.owner is not None]
    if with_owner_column:
        owned = sum(not row.unowned for row in with_owner_column)
        add("task_ownership", "Task ownership", owned, len(with_owner_column),
            f"{owned} of {len(with_owner_column)} open tasks have an owner")
    findings = [item for section in analysis.values() if isinstance(section, dict)
                for items in section.values() if isinstance(items, list)
                for item in items if isinstance(item, dict)]
    if findings:
        verified = len(_verified(findings))
        add("evidence_quality", "Evidence quality", verified, len(findings),
            f"{verified} of {len(findings)} findings match a quote in the documents")
    return measures


def open_tasks(rows: list[TaskRow], today: dt.date) -> list[dict]:
    """Open task-list rows with their problems, for the work heat map. No model is involved."""
    soon = today + dt.timedelta(days=DUE_SOON_DAYS)
    tasks = []
    for row in rows:
        if row.closed:
            continue
        due = parse_date(row.due or "")
        problems = [name for name, found in (
            ("blocked", row.blocked), ("overdue", row.overdue(today)),
            ("due_soon", due is not None and today <= due <= soon), ("no_owner", row.unowned)) if found]
        workstream = row.workstream
        if workstream is not None and workstream.lower() in {"", "(blank)"}:
            workstream = "No workstream"
        tasks.append({"id": row.id, "name": row.name, "workstream": workstream,
                      "owner": "No owner" if row.unowned else row.owner, "due": row.due, "problems": problems})
    return tasks


def _in_task_list(item: dict, rows: list[TaskRow], word: str) -> bool:
    """True when the task list part already counts this finding, so the notes part must not."""
    if item.get("origin") == "rule":
        return True
    if not rows:
        return False
    text = " ".join(str(item.get(key) or "") for key in ("description", "affected_work", "evidence"))
    if rows_named(text, rows):
        return True
    # A total such as "11 baseline items are overdue", "8 blocked tasks" or "overdue items: 11", but not a date.
    things = r"(?:tasks?|items?|rows?)"
    return bool(re.search(rf"\b\d+ (?:[\w-]+ ){{0,3}}{things}\b[^.|]{{0,20}}\b{word}\b"
                          rf"|\b\d+ (?:[\w-]+ ){{0,2}}{word} (?:[\w-]+ )?{things}\b"
                          rf"|\b{word} {things}: *\**\d", text, re.I))


def _combined(tasks: list[TaskRow], affected: list[TaskRow], findings: list[tuple[str, bool]],
              keeps: dict[str, float]) -> dict:
    """Score = share of open tasks without the problem + points left after findings beyond the task list."""
    note_points = NOTE_POINTS if tasks else 100
    left = float(note_points)
    counted = {name: 0 for name in keeps}
    for kind, known in findings:
        if not known:
            counted[kind] += 1
            left *= keeps[kind]
    result = {"notes": {"points": round(left, 1), "max": note_points, "counted": counted,
                        "already_counted": sum(known for _, known in findings)}, "tasks": None}
    if tasks:
        open_count = sum(not row.closed for row in tasks)
        clear = open_count - len(affected)
        points = TASK_POINTS * (clear / open_count if open_count else 1)
        result["tasks"] = {"points": round(points, 1), "max": TASK_POINTS, "clear": clear, "open": open_count}
        left += points
    return {"score": round(left), **result}


def score_project_health(analysis: dict, rows: list[TaskRow] = (), today: dt.date | None = None) -> dict:
    """Average scope clarity, timeline health and blocker health."""
    today = today or dt.date.today()
    scope = analysis.get("scope", {})
    risks = _verified(analysis.get("risks", {}).get("risks", []))
    blockers = analysis.get("blockers", {})
    scope_fields = ("goals", "milestones", "deliverables", "responsibilities")
    covered = [field for field in scope_fields if _verified(scope.get(field, []))]
    common = {
        "target": PLANNING_TARGET,
        "comparison_note": "The target is an internal planning threshold, not a measured industry average.",
    }
    if not covered:
        return {**common, "status": "insufficient_evidence", "score": None,
                "dimensions": None, "confidence": "low",
                "method": "No verified scope evidence; project health cannot be scored."}

    all_risks = analysis.get("risks", {}).get("risks", [])
    all_blockers = blockers.get("blockers", []) + blockers.get("pending_decisions", [])
    # Scope and technical risks are listed but not scored: they do not measure the schedule.
    timeline = [r for r in risks if r.get("category", "other") in TIMELINE_CATEGORIES]
    unscored = [r for r in risks if r not in timeline]
    active_blockers = _verified(blockers.get("blockers", []))
    pending_decisions = _verified(blockers.get("pending_decisions", []))

    scope_score = 25 * len(covered)
    tracked = [row for row in rows if row.tracked]
    dated = [row for row in tracked if parse_date(row.due or "")]
    overdue = [row for row in dated if not row.closed and row.overdue(today)]
    blocked = [row for row in tracked if row.blocked]
    levels = [r["severity"] if r.get("severity") in RISK_KEEPS else "medium" for r in timeline]
    timeline_parts = _combined(dated, overdue, [(level, bool(dated) and _in_task_list(risk, overdue, "overdue"))
                                                for risk, level in zip(timeline, levels)], RISK_KEEPS)
    blocker_parts = _combined(
        tracked, blocked, [(kind, _in_task_list(item, blocked, "blocked")) for kind, items in
                           (("blocker", active_blockers), ("decision", pending_decisions)) for item in items],
        BLOCKER_KEEPS)
    dimensions = {
        "scope_clarity": {"score": scope_score, "verified_fields": covered,
                          **_evidence_quality(analysis, "scope", [item for field in scope_fields
                                                                  for item in scope.get(field, [])]),
                          "drivers": [_driver(item) for field in scope_fields
                                      for item in _verified(scope.get(field, []))]},
        "timeline_risk": {**timeline_parts, "verified_risks": len(timeline),
                          "unscored_risks": [_driver(item) for item in unscored],
                          **_evidence_quality(analysis, "risks", all_risks, bool(dated)),
                          "severity_counts": {level: levels.count(level)
                                              for level in ("high", "medium", "low")},
                          "drivers": [{**_driver(item), "severity": item.get("severity", "medium")}
                                      for item in timeline]},
        "blockers": {**blocker_parts, "verified_blockers": len(active_blockers),
                     "verified_pending_decisions": len(pending_decisions),
                     **_evidence_quality(analysis, "blockers", all_blockers, bool(tracked)),
                     "drivers": [_driver(item) for item in active_blockers + pending_decisions]},
    }
    for key in DIMENSION_KEYS:
        dimension = dimensions[key]
        if dimension["status"] != "scored":
            dimension["score"] = None
        dimension["weight"] = 1 / 3
        dimension["target"] = PLANNING_TARGET
        dimension["gap"] = None if dimension["score"] is None else dimension["score"] - dimension["target"]

    confidence = min((dimensions[key]["confidence"] for key in DIMENSION_KEYS), key=CONFIDENCE.index)
    missing = [f"{DIMENSION_LABELS[key]}: {dimensions[key]['reason']}" for key in DIMENSION_KEYS
               if dimensions[key]["score"] is None]
    if missing:
        return {**common, "status": "insufficient_evidence", "score": None,
                "dimensions": dimensions, "confidence": confidence,
                "method": "Project health cannot be scored yet. " + " ".join(missing)}

    scores = [dimensions[key]["score"] for key in DIMENSION_KEYS]
    return {
        **common, "status": "scored", "score": round(sum(scores) / 3), "confidence": confidence,
        "dimensions": dimensions,
        "method": ("Overall score is the equal average of three 0-100 dimensions. Scope awards 25 "
                   "points per verified goals, milestones, deliverables and responsibilities section. "
                   "Timeline and blocker health give up to 70 points for the share of open tasks that are not "
                   "overdue or not blocked. The other 30 points are for verified findings beyond the task list. "
                   "Each high/medium/low risk removes 15/8/3% of the points still left, leaving out scope and "
                   "technical risks. Each blocker removes 15% and each pending decision 5%. "
                   "A finding about a task already counted as overdue or blocked is not counted again. "
                   "Without a task list, findings decide all 100 points. A dimension has no score when its agent did not run, when none of its "
                   "findings could be verified, or when it found nothing after reading only part of the "
                   "documents and there is no task list. This is a heuristic based on retrieved evidence, not a delivery prediction."),
    }
