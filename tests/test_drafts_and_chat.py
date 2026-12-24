import datetime as dt
import json

import pytest

from app.agents.assistant import answer_question
from app.agents.documentation_agent import DocumentationAgent
from app.agents.health import _in_task_list, open_tasks, score_project_health, supporting_measures
from app.agents.task_rows import TaskRow, task_rows
from app.rag.pipeline import KnowledgeBase


QUOTE = "Payment integration is explicitly out of scope for this release."


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def generate(self, system, prompt):
        self.calls.append(prompt)
        return self.reply


def test_documentation_agent_generates_structured_grounded_items(tmp_path):
    source = tmp_path / "proposal.txt"
    source.write_text(QUOTE, encoding="utf-8")
    kb = KnowledgeBase("docs")
    kb.ingest_file(source)
    llm = FakeLLM(json.dumps({"user_stories": [{"story": "Do not offer payments",
                                                "evidence": QUOTE, "source": "proposal.txt"}],
                               "risk_register": [{"risk": "Check payments", "evidence": QUOTE,
                                                  "source": "wrong.txt"}],
                               "action_items": []}))

    result = DocumentationAgent(kb, llm).run()

    assert result.user_stories[0].verified is True
    assert result.risk_register[0].verified is False
    assert result.risk_register[0].mitigation is None
    assert result.action_items == []
    assert "risk register" in llm.calls[0].lower()


def test_health_score_uses_only_verified_findings_and_explains_formula():
    yes = {"verified": True}
    no = {"verified": False}
    analysis = {
        "scope": {"goals": [yes], "milestones": [yes], "deliverables": [no],
                  "responsibilities": [yes]},
        "risks": {"risks": [{"verified": True, "severity": "high"},
                            {"verified": False, "severity": "high"}]},
        "blockers": {"blockers": [yes, no], "pending_decisions": [yes]},
    }

    result = score_project_health(analysis)

    assert result["score"] == 80  # (75 + 85 + 81) / 3
    assert result["dimensions"]["timeline_risk"]["verified_risks"] == 1
    assert result["dimensions"]["blockers"]["verified_blockers"] == 1
    assert "heuristic" in result["method"]
    assert score_project_health({})["score"] is None


def test_open_tasks_carry_the_problems_shown_on_the_heat_map():
    chunk = {"metadata": {"source_type": "csv", "filename": "t.csv"}, "text": "\n".join([
        "Task_ID: T-1 | Workstream: WS-1 | Task: Late | Owner: Ana | Baseline_Due: 2026-01-31 | Status: Blocked",
        "Task_ID: T-2 | Workstream: (blank) | Task: Next | Owner: (blank) | Baseline_Due: 2026-02-15 | Status: Open",
        "Task_ID: T-3 | Workstream: WS-1 | Task: Later | Owner: Bo | Baseline_Due: 2026-02-16 | Status: Open",
        "Task_ID: T-4 | Workstream: WS-1 | Task: Old | Owner: Bo | Baseline_Due: 2026-01-01 | Status: Done"])}
    tasks = open_tasks(task_rows([chunk]), dt.date(2026, 2, 1))
    assert [(t["id"], t["workstream"], t["owner"], t["problems"]) for t in tasks] == [
        ("T-1", "WS-1", "Ana", ["blocked", "overdue"]),
        ("T-2", "No workstream", "No owner", ["due_soon", "no_owner"]),
        ("T-3", "WS-1", "Bo", [])]


def test_combined_score_uses_the_task_list_and_the_notes_without_counting_twice():
    today = dt.date(2026, 2, 1)
    rows = [TaskRow("t.csv", "", f"Job {i}", "Ana", "2026-01-01" if i < 2 else "2026-03-01", i < 1, False, id=f"T-{i}")
            for i in range(10)]
    high = {"verified": True, "severity": "high", "category": "schedule"}
    analysis = {
        "scope": {"goals": [{"verified": True}]},
        "risks": {"risks": [{**high, "description": "Supplier is slow"}, {**high, "description": "T-1 is late"},
                            {**high, "description": "2 items are overdue"}, {**high, "description": "x", "origin": "rule"}]},
        "blockers": {"blockers": [{"verified": True, "description": "T-0 waits for legal"},
                                  {"verified": True, "description": "No test site"}], "pending_decisions": []}}
    found = score_project_health(analysis, rows, today)["dimensions"]
    assert found["timeline_risk"]["tasks"] == {"points": 56.0, "max": 70, "clear": 8, "open": 10}
    assert found["timeline_risk"]["notes"]["counted"] == {"high": 1, "medium": 0, "low": 0}
    assert found["timeline_risk"]["score"] == 82                 # 56 + 30 * 0.85
    assert found["blockers"]["score"] == 88 and found["blockers"]["notes"]["already_counted"] == 1   # 63 + 25.5
    many = {**analysis, "risks": {"risks": [{**high, "description": "Supplier"}] * 20}}
    assert score_project_health(many, rows, today)["dimensions"]["timeline_risk"]["score"] == 57


@pytest.mark.parametrize("text,known", [
    ("11 baseline items are overdue", True), ("baseline-overdue items: **11**", True), ("8 blocked tasks remain", True),
    ("T-0 waits for legal", True), ("Vendor blocked since 5 January", False), ("Testing is overdue by 2 weeks", False)])
def test_totals_and_named_tasks_are_already_counted(text, known):
    row = TaskRow("t.csv", "", "Job 0", "Ana", "2026-01-01", True, False, id="T-0")
    word = "blocked" if "blocked" in text or "T-0" in text else "overdue"
    assert _in_task_list({"evidence": text}, [row], word) is known


def test_task_list_scores_a_partly_read_project_without_findings():
    part = {"coverage": {"partial": True, "chunks_used": 1, "chunks_total": 9}}
    analysis = {"scope": {"goals": [{"verified": True}], **part}, "risks": {"risks": [], **part},
                "blockers": {"blockers": [], "pending_decisions": [], **part}}
    row = TaskRow("t.csv", "", "Job", "Ana", "2026-03-01", False, False)
    result = score_project_health(analysis, [row], dt.date(2026, 2, 1))
    assert result["dimensions"]["blockers"]["score"] == 100 and result["confidence"] == "low"
    row.tracked = False                                          # no status column: not usable for scoring
    assert score_project_health(analysis, [row], dt.date(2026, 2, 1))["score"] is None


def test_supporting_measures_come_from_the_task_list_and_quotes():
    rows = [TaskRow("t.csv", "", "a", "Ana", "2026-01-01", False, True, completed="2026-01-05"),
            TaskRow("t.csv", "", "b", "", "2026-01-02", True, False),
            TaskRow("t.csv", "", "c", "Bo", None, False, False)]
    analysis = {"scope": {"goals": [{"verified": True}, {"verified": False}]}}
    found = {m["key"]: (m["count"], m["total"], m["score"])
             for m in supporting_measures(analysis, rows, dt.date(2026, 2, 1))}
    assert found == {"planned_dates": (1, 2, 50), "due_work_closed": (1, 2, 50), "finished_on_time": (0, 1, 0),
                     "task_ownership": (1, 2, 50), "evidence_quality": (1, 2, 50)}
    assert supporting_measures({}, [], dt.date(2026, 2, 1)) == []


def test_assistant_checks_citation_filename_and_quote():
    hit = {"text": QUOTE, "metadata": {"filename": "proposal.txt", "chunk_index": 0}}

    class KB:
        def retrieve(self, query, k):
            return [hit]

    valid = FakeLLM(json.dumps({"answer": "Payments are out of scope.",
                                "citations": [{"source": "proposal.txt", "evidence": QUOTE}]}))
    result = answer_question(KB(), valid, "Are payments in scope?",
                             [{"role": "user", "content": "Tell me about scope"}])
    assert result["grounded"] is True
    assert result["citations"] == [{"source": "proposal.txt", "evidence": QUOTE}]
    assert "Tell me about scope" in valid.calls[0]

    wrong_source = FakeLLM(json.dumps({"answer": "Payments are in scope.",
                                       "citations": [{"source": "other.txt", "evidence": QUOTE}]}))
    rejected = answer_question(KB(), wrong_source, "Are payments in scope?")
    assert rejected["grounded"] is False
    assert rejected["citations"] == []
    assert "couldn't verify" in rejected["answer"]


@pytest.mark.parametrize("filename,quote", [
    ("proposal.pdf", "Payment integration is explicitly out of scope for this release."),
    ("srs.docx", "Organizers can create an event with title, date, venue and capacity."),
    ("meeting_notes.txt", "Riya to fix the migration and share the API contract by 21 November."),
    ("tasks.csv", "Task: Email reminder service | Owner: (blank)"),
])
def test_assistant_retrieves_and_cites_each_sample_format(samples, filename, quote):
    kb = KnowledgeBase("chat_samples")
    for name in ("proposal.pdf", "srs.docx", "meeting_notes.txt", "tasks.csv"):
        kb.ingest_file(samples / name)
    llm = FakeLLM(json.dumps({"answer": quote,
                              "citations": [{"source": filename, "evidence": quote}]}))

    result = answer_question(kb, llm, quote)

    assert result["grounded"] is True
    assert result["citations"][0]["source"] == filename
