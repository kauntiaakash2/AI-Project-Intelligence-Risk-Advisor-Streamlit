from app.agents.base import BaseAgent
from app.agents.schemas import Blocker, BlockerResult
from app.agents.task_rows import TaskRow, is_status_line, mentions, rows_named


class BlockerAgent(BaseAgent):
    name = "blockers"
    result_model = BlockerResult
    queries = [
        "action items to do follow up will",
        "blocked blocker waiting on stuck",
        "decision pending needs input approval",
        "open issue unresolved unassigned",
        "progress update status report",
    ]
    task = ("From meeting notes and progress updates, extract (a) action items with owner and due date "
            "when stated, (b) blockers and unresolved issues that stop or slow work, and (c) decisions that "
            "are still pending and who must provide input. Use null for owner or date that is not stated. "
            "Action items are commitments made in meeting notes or updates. Do not turn every row of a task "
            "list into an action item: include a task-list row only if its status is not Done and it clearly "
            "needs action.")
    output_format = """{
  "action_items": [{"task": "...", "owner": "name or null", "due_date": "as written or null",
                    "status": "open | in progress | done | null", "evidence": "exact quote", "source": "file.txt"}],
  "blockers": [{"description": "...", "affected_work": "... or null", "owner": "... or null",
                "evidence": "...", "source": "..."}],
  "pending_decisions": [{"description": "...", "needs_input_from": "... or null",
                         "evidence": "...", "source": "..."}],
  "not_found": ["..."]
}"""

    def add_rule_findings(self, result: BlockerResult, rows: list[TaskRow]) -> None:
        # Models often copy register entries. Report each task once and name it; keep every real sentence.
        attention = [r for r in rows if not r.closed and (r.blocked or r.unowned or r.overdue(self.today))]
        result.action_items = self._one_per_task(result.action_items, "task", rows, attention)
        result.blockers = self._one_per_task(result.blockers, "description", rows, [r for r in rows if r.blocked])
        found = list(result.blockers)
        result.blockers += [
            Blocker(description=f"{row.name} is marked as blocked in the task list.",
                    affected_work=row.name, owner=row.stated_owner,
                    evidence=row.text, source=row.source, verified=True, origin="rule")
            for row in rows if row.blocked and not mentions(found, row)]

    @staticmethod
    def _one_per_task(items: list, label: str, rows: list[TaskRow], wanted: list[TaskRow]) -> list:
        kept, reported = [], set()
        for item in items:
            if not is_status_line(item.evidence, rows):
                kept.append(item)
                continue
            stated = " ".join(str(v) for k, v in item.model_dump().items() if k not in ("evidence", "source"))
            named = rows_named(stated, rows) or rows_named(item.evidence, rows)
            if not named:
                kept.append(item)
                continue
            new = [row for row in named if row in wanted and row.text not in reported]
            # A blocked row that is dropped here as unverified is added back from the task list.
            if not new or (label == "description" and not item.verified):
                continue
            reported.update(row.text for row in new)
            text = getattr(item, label)
            if not any(row.name.lower() in text.lower() for row in new):
                names = " and ".join(row.name for row in new)
                setattr(item, label, names if label == "task" else f"{names}: {text}")
            if label == "description" and len(new) == 1:      # the task list knows these; the model guesses
                item.affected_work, item.owner = new[0].name, new[0].stated_owner or item.owner
            kept.append(item)
        return kept
