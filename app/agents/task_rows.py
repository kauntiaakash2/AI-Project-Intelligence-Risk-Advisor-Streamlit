"""Find blocked, unowned and overdue task-list rows in code, so none depend on the model."""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass

NAME = ("task", "task name", "title", "name", "summary", "item", "work item", "activity", "issue", "description")
ID = ("task id", "id", "key", "ticket", "issue key")
OWNER = ("owner", "task owner", "owner name", "assignee", "assigned to", "assigned", "responsible", "responsible person")
STATUS = ("status", "task status", "state", "progress")
DUE = ("due", "due date", "due by", "deadline", "end date", "target date", "finish date",
       # The original commitment decides what is overdue, so baseline comes before forecast.
       "baseline due", "baseline due date", "planned due", "planned due date", "forecast due", "forecast due date")
WORKSTREAM = ("workstream", "work stream", "module", "component", "epic", "area")
COMPLETED = ("actual completed", "completed on", "completed date", "completion date", "actual end", "actual end date")
FLAG = ("blocked", "is blocked")

_NO_OWNER = {"", "(blank)", "unassigned", "none", "tbd", "n/a", "na", "-", "unknown", "nobody", "no owner"}
_CLOSED = re.compile(r"^(done|completed?|closed|resolved|cancell?ed|finished|deferred)\b", re.I)
_BLOCKED = re.compile(r"\b(blocked|stuck|on hold)\b", re.I)
_NOT_BLOCKED = re.compile(r"\b(not|no longer|never)\s+(blocked|stuck|on hold)\b", re.I)
_DATE_FORMATS = ("%Y-%m-%d", "%Y/%m/%d", "%d %b %Y", "%d %B %Y", "%b %d, %Y", "%B %d, %Y",
                 "%b %d %Y", "%B %d %Y", "%d-%b-%Y")


@dataclass
class TaskRow:
    source: str
    text: str
    name: str
    owner: str | None      # None: this file has no owner column
    due: str | None
    blocked: bool
    closed: bool
    id: str = ""
    workstream: str | None = None      # None: this file has no such column
    tracked: bool = True               # False: no status, so open and closed work look the same
    completed: str | None = None

    @property
    def unowned(self) -> bool:
        return self.owner is not None and self.owner.lower() in _NO_OWNER

    @property
    def stated_owner(self) -> str | None:
        return None if self.owner is None or self.unowned else self.owner

    def overdue(self, today: dt.date) -> bool:
        due = parse_date(self.due or "")
        return due is not None and due < today


def parse_date(value: str) -> dt.date | None:
    """Parse unambiguous dates only: 03/04/2026 could mean two days, so it is ignored."""
    value = value.strip()
    for fmt in _DATE_FORMATS:
        try:
            return dt.datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    match = re.fullmatch(r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})", value)
    if match:
        first, second, year = map(int, match.groups())
        if first > 12 or second > 12 or first == second:
            day, month = (first, second) if first > 12 else (second, first)
            try:
                return dt.date(year, month, day)
            except ValueError:
                return None
    return None


def _cells(line: str) -> dict[str, str]:
    cells: dict[str, str] = {}
    last = None
    for part in line.split(" | "):
        column, separator, value = part.partition(": ")
        if separator:
            last = column.strip().lower().replace("_", " ")
            cells.setdefault(last, value.strip())
        elif last:                                       # the value itself contained " | "
            cells[last] += f" | {part}"
    return cells


def _pick(cells: dict[str, str], names: tuple[str, ...]) -> str | None:
    return next((cells[name] for name in names if name in cells), None)


def task_rows(chunks: list[dict]) -> list[TaskRow]:
    """Read rows from CSV chunks. Files without an owner, status or due column are not task lists."""
    rows = []
    for chunk in chunks:
        if chunk["metadata"].get("source_type") != "csv":
            continue
        for line in chunk["text"].splitlines():
            cells = _cells(line)
            owner, status, due = (_pick(cells, names) for names in (OWNER, STATUS, DUE))
            flag = _pick(cells, FLAG)
            if owner is None and status is None and due is None and flag is None:
                continue
            name = _pick(cells, NAME)
            if not name or name == "(blank)":
                name = next((v for v in cells.values() if v != "(blank)"), "Unnamed task")
            state = status or ""
            closed = bool(_CLOSED.search(state))
            blocked = (bool(_BLOCKED.search(state)) and not _NOT_BLOCKED.search(state)) or \
                (flag or "").lower() in {"yes", "y", "true", "1"}
            rows.append(TaskRow(chunk["metadata"]["filename"], line.strip(), name, owner,
                                None if due == "(blank)" else due, blocked and not closed, closed, _pick(cells, ID) or "",
                                _pick(cells, WORKSTREAM), status is not None or flag is not None,
                                _pick(cells, COMPLETED)))
    return rows


def _word(value: str) -> str:
    return rf"(?<![\w-]){re.escape(value.lower())}(?![\w-])"


def rows_named(text: str, rows: list[TaskRow]) -> list[TaskRow]:
    """Rows whose name, or letter-and-digit ID such as T-104, appears in the text."""
    text = text.lower()
    return [row for row in rows if re.search(_word(row.name), text)
            or (re.search(r"[a-z]", row.id, re.I) and re.search(r"\d", row.id) and re.search(_word(row.id), text))]


def is_status_line(evidence: str, rows: list[TaskRow]) -> bool:
    """True for a copied register entry ('T-104: Blocked'), as opposed to a sentence about the task."""
    text = " ".join(evidence.lower().split())
    return any((len(text) >= 8 and text in " ".join(row.text.lower().split()))
               or (row.id and re.search(_word(row.id) + r"[^|.]*:\s*(done|in progress|blocked|not started|deferred)\b", text))
               or text.startswith(f"task_id: {row.id.lower()} |") for row in rows)


def mentions(items: list, row: TaskRow, keywords: str = "") -> bool:
    """True if a verified finding already reports this row (and, when given, the same problem).

    The model may have quoted another file, such as meeting notes, for the same task.
    """
    name = re.compile(rf"(?<!\w){re.escape(row.name.lower())}(?!\w)")
    for item in items:
        text = " ".join(str(v) for v in item.model_dump().values()).lower()
        if item.verified and name.search(text) \
                and (not keywords or re.search(keywords, text)):
            return True
    return False


def name_list(rows: list[TaskRow], limit: int = 15) -> str:
    names = ", ".join(row.name for row in rows[:limit])
    return names + (f" and {len(rows) - limit} more" if len(rows) > limit else "")
