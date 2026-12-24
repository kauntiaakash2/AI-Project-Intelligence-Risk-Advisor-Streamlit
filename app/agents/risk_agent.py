from app.agents.base import BaseAgent
from app.agents.schemas import Risk, RiskResult, ScopeResult
from app.agents.task_rows import TaskRow, mentions, name_list


class RiskAgent(BaseAgent):
    name = "risks"
    result_model = RiskResult
    queries = [
        "deadline due date schedule",
        "delay delayed behind schedule slipped",
        "depends on dependency prerequisite waiting for approval",
        "not started unassigned no owner",
        "risk concern issue problem failed",
        "resource availability capacity workload",
    ]
    task = ("Identify risks to on-time delivery that are supported by the documents: schedule risks "
            "(late or overdue work compared with today's date), dependency gaps (work that depends on "
            "something unapproved, unassigned or unscheduled), resource gaps (work with no owner) and "
            "delivery challenges. For each, state the likely delivery impact (forecast) and one practical "
            "mitigation. Severity: high = threatens a milestone date, medium = may cause slippage, low = minor.")
    output_format = """{
  "risks": [{
    "description": "...",
    "category": "schedule | dependency | resource | scope | technical | other",
    "severity": "high | medium | low",
    "forecast": "likely impact if not addressed",
    "suggested_mitigation": "...",
    "evidence": "exact quote", "source": "file.csv"
  }],
  "not_found": ["..."]
}"""

    def __init__(self, *args, scope: ScopeResult | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.scope = scope

    def extra_context(self) -> str:
        if not self.scope:
            return ""
        brief = {
            "milestones": [m.model_dump(include={"name", "due_date"}) for m in self.scope.milestones],
            "responsibilities": [r.model_dump(include={"person", "role_or_task"}) for r in self.scope.responsibilities],
        }
        return ("Scope summary extracted earlier (use it for context only; evidence must still be quoted "
                f"from the documents):\n{brief}")

    def add_rule_findings(self, result: RiskResult, rows: list[TaskRow]) -> None:
        # One risk per file and problem: a long task list is one ownership gap, not fifty.
        checks = (
            ("resource", "medium", "no owner", r"owner|assign", lambda r: r.unowned,
             "Unowned work may not start or finish on time.", "Assign an owner to each task."),
            ("schedule", "high", "passed the due date without being closed", r"overdue|late\b|past|behind|delay|slip",
             lambda r: r.overdue(self.today),
             "Later work and milestones may slip.", "Agree a new date or reduce scope for each task."),
        )
        found = list(result.risks)
        for source in dict.fromkeys(row.source for row in rows):
            for category, severity, label, words, test, forecast, mitigation in checks:
                missed = [r for r in rows if r.source == source and not r.closed and test(r)
                          and not mentions(found, r, words)]
                if missed:
                    count = f"{len(missed)} open task" + ("s have " if len(missed) > 1 else " has ")
                    result.risks.append(Risk(
                        description=f"{count}{label}: {name_list(missed)}.", category=category,
                        severity=severity, forecast=forecast, suggested_mitigation=mitigation,
                        evidence=missed[0].text, source=source, verified=True, origin="rule"))
