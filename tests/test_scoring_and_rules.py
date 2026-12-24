"""Regression tests for silent data loss, over-optimistic scores and unsupported chat claims."""
import datetime as dt
import json
import re
from types import SimpleNamespace

import pytest

from app.agents.assistant import answer_question
from app.agents.base import quotes_row
from app.agents.blocker_agent import BlockerAgent
from app.agents.documentation_agent import DocumentationAgent
from app.agents.health import score_project_health
from app.agents.llm import AgentError, GroqClient, ReplyCache
from app.agents.risk_agent import RiskAgent
from app.agents.scope_agent import ScopeAgent
from app.agents.task_rows import parse_date, task_rows
from app.ingestion.loader import load_document
from app.ingestion.parsers import IngestionError
from app.rag.pipeline import KnowledgeBase

TODAY = dt.date(2026, 7, 1)


class FakeLLM:
    def __init__(self, reply="{}"):
        self.reply, self.prompts = reply, []

    def generate(self, system, prompt):
        self.prompts.append(prompt)
        return self.reply(prompt) if callable(self.reply) else self.reply


def index(tmp_path, project, **files):
    kb = KnowledgeBase(project)
    for name, content in files.items():
        path = tmp_path / name.replace("_", ".")
        path.write_bytes(content if isinstance(content, bytes) else content.encode())
        kb.ingest_file(path)
    return kb


def load(tmp_path, name, content):
    path = tmp_path / name
    path.write_bytes(content if isinstance(content, bytes) else content.encode())
    return load_document(path)


# ---- 1. coverage of large projects ----
@pytest.fixture
def big(tmp_path):
    rows = [f"T{i},Build module {i},{'' if i % 50 == 0 else 'Asha'},{'Blocked' if i % 9 == 0 else 'In Progress'},"
            f"2026-{'06' if i % 100 == 0 else '08'}-10" for i in range(1, 301)]
    return index(tmp_path, "big", tasks_csv="ID,Task,Owner,Status,Due\n" + "\n".join(rows))


def test_every_blocked_row_is_found_in_a_large_task_list(big):
    result = BlockerAgent(big, FakeLLM(), today=TODAY).run()
    assert {b.affected_work for b in result.blockers} == {f"Build module {i}" for i in range(9, 301, 9)}
    assert len(result.blockers) == 33
    assert all(b.verified and b.origin == "rule" and b.evidence.startswith("ID: T") for b in result.blockers)


def test_unowned_and_overdue_rows_become_one_risk_each(big):
    risks = {r.category: r for r in RiskAgent(big, FakeLLM(), today=TODAY).run().risks}
    assert risks["resource"].description.startswith("6 open tasks have no owner: Build module 50,")
    assert risks["schedule"].description.startswith("3 open tasks have passed the due date")
    assert risks["schedule"].severity == "high"


def test_batches_cover_all_chunks_and_partial_reading_is_reported(big, monkeypatch):
    monkeypatch.setenv("AGENT_MAX_BATCHES", "50")
    llm = FakeLLM()
    full = ScopeAgent(big, llm).run()
    seen = set(re.findall(r"ID: (T\d+) ", "".join(llm.prompts)))
    assert len(seen) == 300 and len(llm.prompts) > 1
    assert not full.coverage.partial and full.coverage.chunks_used == full.coverage.chunks_total

    monkeypatch.setenv("AGENT_MAX_BATCHES", "1")
    llm = FakeLLM()
    part = ScopeAgent(big, llm).run()
    assert len(llm.prompts) == 1 and part.coverage.partial
    assert part.coverage.chunks_used < part.coverage.chunks_total and part.coverage.task_rows_checked == 300


def test_batch_results_are_verified_then_merged(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_MAX_CONTEXT_WORDS", "1")            # one chunk per prompt
    kb = index(tmp_path, "merge", a_txt="The launch goal is 200 users.", b_txt="Riya leads the backend team.")
    goal = {"description": "200 users", "evidence": "The launch goal is 200 users.", "source": "a.txt"}

    def reply(prompt):
        if "Riya" in prompt:                                      # repeats the goal without its context
            return json.dumps({"goals": [goal], "not_found": ["no goal stated"], "responsibilities": [
                {"person": "Riya", "role_or_task": "backend", "evidence": "Riya leads the backend team.",
                 "source": "b.txt"}]})
        return json.dumps({"goals": [goal], "not_found": ["no owner stated"]})

    result = ScopeAgent(kb, FakeLLM(reply)).run()
    assert [g.verified for g in result.goals] == [True]
    assert [r.person for r in result.responsibilities] == ["Riya"]
    assert "no goal stated" not in result.not_found and "no owner stated" not in result.not_found
    assert any("milestones" in text for text in result.not_found)


def test_rules_do_not_repeat_model_findings_or_flag_closed_rows(tmp_path):
    kb = index(tmp_path, "rules", t_csv=(
        "Task,Owner,Status,Due\nLogin,,Blocked,2026-08-01\nPay,,Done,2026-01-01\n"
        "Search,Ravi,Not blocked,2026-08-01\nDeploy,Asha,Blocked,2026-08-01\n"))
    row = "Task: Login | Owner: (blank) | Status: Blocked | Due: 2026-08-01"
    model = {"blockers": [{"description": "Login is stuck", "evidence": row, "source": "t.csv", "origin": "rule"}]}
    blockers = BlockerAgent(kb, FakeLLM(json.dumps(model)), today=TODAY).run().blockers
    assert [(b.description, b.origin) for b in blockers] == [
        ("Login is stuck", "model"), ("Deploy is marked as blocked in the task list.", "rule")]
    risks = RiskAgent(kb, FakeLLM(), today=TODAY).run().risks
    assert [r.description for r in risks] == ["1 open task has no owner: Login."]


def test_csv_without_task_columns_adds_no_findings(tmp_path):
    kb = index(tmp_path, "prices", p_csv="Product,Price\nBlocked drain kit,5\n")
    result = BlockerAgent(kb, FakeLLM()).run()
    assert result.blockers == [] and result.coverage.task_rows_checked == 0


def test_ambiguous_dates_are_not_guessed():
    assert parse_date("03/04/2026") is None and parse_date("soon") is None
    assert parse_date("25/12/2026") == parse_date("12/25/2026") == parse_date("25 Dec 2026") == dt.date(2026, 12, 25)


def test_quotes_survive_copied_headers_and_typographic_characters(tmp_path):
    kb = index(tmp_path, "typo", n_txt="The sign-in can’t start until “keys” arrive.")
    reply = {"blockers": [{"description": "keys", "source": "n.txt (chunk 0)",
                           "evidence": "The sign\u2011in can't start until \"keys\" arrive."},
                          {"description": "other", "source": "other.txt (chunk 0)", "evidence": "can't start until"}]}
    first, second = BlockerAgent(kb, FakeLLM(json.dumps(reply))).run().blockers
    assert first.verified and first.source == "n.txt"
    assert not second.verified


def test_one_responsibility_per_person_and_no_routine_task_actions(tmp_path):
    kb = index(tmp_path, "people", t_csv="Task,Owner,Status\nBuild login,Tomas,Not Started\nBuild search,,Not Started\n",
               n_txt="Tomas Berg leads backend. Hana Sato owns design. Tomas to fix the import.")
    note = {"source": "n.txt"}
    row = {"evidence": "Task: Build login | Owner: Tomas | Status: Not Started", "source": "t.csv"}
    scope = {"responsibilities": [
        {"person": "Tomas", "role_or_task": "Build login", **row},
        {"person": "Tomas Berg", "role_or_task": "Backend", "evidence": "Tomas Berg leads backend.", **note},
        {"person": "Hana Sato", "role_or_task": "Design", "evidence": "Hana Sato owns design.", **note}]}
    people = ScopeAgent(kb, FakeLLM(json.dumps(scope))).run().responsibilities
    assert [(p.person, p.role_or_task) for p in people] == [
        ("Tomas Berg", "Build login; Backend"), ("Hana Sato", "Design")]
    actions = {"action_items": [{"task": "Build login", **row},
                                {"task": "Build search", "source": "t.csv", "evidence": "Task: Build search | Owner: (blank)"},
                                {"task": "Fix import", "evidence": "Tomas to fix the import.", **note}]}
    kept = BlockerAgent(kb, FakeLLM(json.dumps(actions)), today=TODAY).run().action_items
    assert [a.task for a in kept] == ["Build search", "Fix import"]


def test_register_style_columns_and_deferred_rows(tmp_path):
    kb = index(tmp_path, "register", t_csv=(
        "Task_ID,Task,Owner,Baseline_Due,Forecast_Due,Status\n"
        "T-1,Load test,Ana,2020-01-01,2099-01-01,In Progress\n"
        "T-2,Third site,Ana,2020-01-01,,Deferred\nT-3,Go live,Ana,2099-01-01,,Not Started\n"))
    rows = task_rows(kb.chunks())
    assert [r.name for r in rows if r.overdue(TODAY) and not r.closed] == ["Load test"]


def test_extra_batches_are_filled_by_relevance(tmp_path):
    kb = index(tmp_path, "order", a_txt="Unrelated history.", b_txt="Blocked waiting on approval.")
    agent = BlockerAgent(kb, FakeLLM("{}"), k_per_query=1)
    asked = []
    original = kb.retrieve
    kb.retrieve = lambda q, k=5: asked.append(k) or original(q, k)
    assert sum(map(len, agent.gather_batches(kb.chunks()))) == 2
    assert len(kb.chunks()) in asked


def test_copied_register_lines_are_reported_once_and_named(tmp_path):
    kb = index(tmp_path, "copied", t_csv=(
        "Task_ID,Task,Owner,Due,Status,Note\nT-1,Build export,Ana,2099-01-01,Blocked,Awaiting approval\n"
        "T-2,Verify export,Ana,2099-01-01,Blocked,Awaiting approval\nT-3,Build login,Ana,2099-01-01,In Progress,Underway\n"),
        u_txt="T-1: Blocked | T-3: In Progress | Export works. Build export cannot start until finance signs the rules.")
    note = {"source": "u.txt"}
    reply = {"blockers": [
        {"description": "Finance has not signed the rules for Build export",
         "evidence": "Build export cannot start until finance signs the rules.", **note},
        {"description": "T-1: Blocked", "evidence": "T-1: Blocked", **note},
        {"description": "T-1: Blocked", "evidence": "T-1: Blocked | T-3: In Progress", **note},
        {"description": "Awaiting approval", "affected_work": "Verify export", "evidence": "Awaiting approval", "source": "t.csv"}],
        "action_items": [{"task": "Export works.", "evidence": "T-3: In Progress | Export works.", **note}]}
    result = BlockerAgent(kb, FakeLLM(json.dumps(reply)), today=TODAY).run()
    assert [b.description for b in result.blockers] == [
        "Finance has not signed the rules for Build export", "Build export: T-1: Blocked", "Verify export: Awaiting approval"]
    assert result.action_items == []


def test_quote_may_skip_cells_of_one_task_row_only():
    text = "Task: Build search | Owner: Ana | Status: Done\nTask: Build login | Owner: Raj | Status: Blocked"
    assert quotes_row("Task: Build search | Status: Done", text)
    assert quotes_row("Task: Build login | [...] | Status: Blocked", text)
    assert not quotes_row("Task: Build search | Status: Blocked", text)       # cells from two rows
    assert not quotes_row("Status: Done | Task: Build search", text)          # wrong order
    assert not quotes_row("Task: Build | Status: Done", text)                 # part of a cell
    assert not quotes_row("Status: Done", text)


def test_drafts_list_tasks_that_need_action_and_blockers_use_the_task_owner(tmp_path):
    kb = index(tmp_path, "drafts", t_csv=(
        "Task_ID,Task,Owner,Due,Status\nT-1,Build export,Ana,2099-01-01,Blocked\nT-2,Build login,,2099-01-01,Not Started\n"
        "T-3,Build menu,Raj,2099-01-01,In Progress\nT-4,Old work,,2020-01-01,Done\n"), n_txt="T-1: Blocked")
    drafts = DocumentationAgent(kb, FakeLLM("{}"), today=TODAY).run()
    assert [(a.task, a.owner, a.status) for a in drafts.action_items] == [
        ("Build export", "Ana", "blocked"), ("Build login", None, None)]
    assert not any("action items" in text for text in drafts.not_found)
    reply = {"blockers": [{"description": "T-1: Blocked", "affected_work": "Wrong task",
                           "evidence": "T-1: Blocked", "source": "n.txt"}]}
    blocker, = BlockerAgent(kb, FakeLLM(json.dumps(reply)), today=TODAY).run().blockers
    assert (blocker.affected_work, blocker.owner) == ("Build export", "Ana")


# ---- 2. health ----
def _analysis(risks=(), blockers=(), **coverage):
    cover = {"coverage": coverage} if coverage else {}
    return {"scope": {"goals": [{"verified": True}], **cover}, "risks": {"risks": list(risks), **cover},
            "blockers": {"blockers": list(blockers), "pending_decisions": [], **cover}}


FULL = {"partial": False, "chunks_used": 2, "chunks_total": 2}
PART = {"partial": True, "chunks_used": 2, "chunks_total": 9}


def test_unverified_findings_do_not_produce_a_perfect_score():
    bad = [{"verified": False, "severity": "high", "category": "schedule"}] * 4
    result = score_project_health(_analysis(bad, bad, **FULL))
    assert result["score"] is None and result["status"] == "insufficient_evidence"
    for key in ("timeline_risk", "blockers"):
        assert result["dimensions"][key]["score"] is None and result["dimensions"][key]["unverified"] == 4
    assert result["dimensions"]["scope_clarity"]["score"] == 25
    assert "Timeline health" in result["method"]


def test_agent_that_did_not_run_has_no_score():
    result = score_project_health({"scope": {"goals": [{"verified": True}]}})
    assert result["score"] is None and "has not run" in result["method"]


def test_partial_reading_needs_findings_and_lowers_confidence():
    assert score_project_health(_analysis(**PART))["score"] is None
    risk = {"verified": True, "severity": "high", "category": "schedule"}
    found = score_project_health(_analysis([risk], [{"verified": True}], **PART))
    assert found["score"] is not None and found["confidence"] == "low"
    assert score_project_health(_analysis(**FULL))["confidence"] == "high"


def test_timeline_leaves_out_scope_and_technical_risks():
    risks = [{"verified": True, "severity": "high", "category": c} for c in ("technical", "scope", "other")]
    timeline = score_project_health(_analysis(risks, **FULL))["dimensions"]["timeline_risk"]
    assert timeline["score"] == 85 and len(timeline["unscored_risks"]) == 2


# ---- 3. chat ----
NOTE = "The login page is due on 10 July 2026. Ravi owns payments. Arjun tests search. The team may slip a week."


def ask(tmp_path, *claims, legacy=None):
    kb = index(tmp_path, "chat", m_txt=NOTE)
    reply = legacy or {"claims": [{"text": text, "citations": [{"source": "m.txt", "evidence": quote}]}
                                  for text, quote in claims]}
    return answer_question(kb, FakeLLM(json.dumps(reply)), "Status?")


def test_false_claim_is_removed_and_true_claim_kept(tmp_path):
    result = ask(tmp_path, ("Login is due on 10 July.", "The login page is due on 10 July 2026."),
                 ("The budget is $5M and the CEO quit.", "The budget is $5M and the CEO quit."),
                 ("The budget is $5M.", "Ravi owns payments."))
    assert result["answer"] == "Login is due on 10 July." and result["grounded"]
    assert result["dropped_claims"] == 2 and len(result["claims"]) == 1


@pytest.mark.parametrize("claim,quote,supported", [
    ("Login is due 2026-07-10.", "The login page is due on 10 July 2026.", True),
    ("Login is due on 12 July.", "The login page is due on 10 July 2026.", False),
    ("Login is due on 10 August.", "The login page is due on 10 July 2026.", False),
    ("Bob owns payments.", "Ravi owns payments.", False),
    ("Arjun handles payments.", "Ravi owns payments.", False),
    ("Payments are owned by Ravi.", "Ravi owns payments.", True),
    ("Work may slip by one week.", "The team may slip a week.", True),
    ("According to the notes, Ravi owns payments.", "Ravi owns payments.", True),
])
def test_claim_details_must_appear_in_the_quote(tmp_path, claim, quote, supported):
    assert ask(tmp_path, (claim, quote))["grounded"] is supported


def test_single_answer_reply_is_checked_as_one_claim(tmp_path):
    mixed = {"answer": "Login is due 10 July. The budget is $5M.",
             "citations": [{"source": "m.txt", "evidence": "The login page is due on 10 July 2026."}]}
    assert not ask(tmp_path, legacy=mixed)["grounded"]
    assert not ask(tmp_path, legacy={"claims": []})["grounded"]


# ---- 4. text decoding ----
@pytest.mark.parametrize("text", ["Rahul can’t finish the API", "Rahul can’t finish the API!"])
@pytest.mark.parametrize("encoding", ["cp1252", "utf-8", "utf-8-sig", "utf-16"])
def test_text_encodings(tmp_path, text, encoding):
    assert load(tmp_path, "n.txt", text.encode(encoding)).text == text
    assert text in load(tmp_path, "n.csv", f"Note,Owner\n{text},Asha\n".encode(encoding)).text


# ---- 5. CSV structure ----
@pytest.mark.parametrize("delimiter", [";", "\t", "|", ","])
def test_delimiters(tmp_path, delimiter):
    rows = [["Task", "Owner", "Due"], ["Login", "Asha", "1 Aug"], ["Pay", "", "2 Aug"]]
    doc = load(tmp_path, "t.csv", "\n".join(delimiter.join(r) for r in rows))
    assert doc.sections[1].text == "Task: Pay | Owner: (blank) | Due: 2 Aug" and not doc.metadata["warnings"]


def test_semicolon_file_with_commas_in_values(tmp_path):
    doc = load(tmp_path, "t.csv", "Task;Owner;Due\nLogin;Asha;1 Aug, late\nPay;;2 Aug\n")
    assert doc.sections[0].text == "Task: Login | Owner: Asha | Due: 1 Aug, late"


def test_uneven_rows_keep_their_columns_and_warn(tmp_path):
    doc = load(tmp_path, "t.csv", "Task,Owner\nLogin,Asha,extra\nPay,Ravi\nShip\nEnd,Meera,\n")
    assert [s.text for s in doc.sections] == [
        "Task: Login | Owner: Asha | Extra cell: extra", "Task: Pay | Owner: Ravi",
        "Task: Ship | Owner: (blank)", "Task: End | Owner: Meera"]
    assert "Row(s) 2, 4 " in doc.metadata["warnings"][0]


def test_quoted_csv_values(tmp_path):
    doc = load(tmp_path, "t.csv", '\n"Task, name",Owner\n"Login\nscreen","A ""B"", C"\n')
    assert doc.sections[0].text == 'Task, name: Login screen | Owner: A "B", C'
    loose = load(tmp_path, "l.csv", 'Task,Owner\n"Big" launch,Asha\n')
    assert "launch | Owner: Asha" in loose.text and loose.metadata["warnings"]
    with pytest.raises(IngestionError):
        load(tmp_path, "bad.csv", 'Task,Owner\n"Login,Asha\nPay,Ravi\n')
    with pytest.raises(IngestionError):
        load(tmp_path, "none.csv", "Task,Owner\n\n")


# ---- 6. larger validation project ----


# ---- provider limits ----

def _minute_limited(times, reply='{"blockers": []}'):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if len(calls) <= times:
            raise RuntimeError("Error code: 429 - tokens per minute (TPM): Limit 8000, Used 4511, Requested 6125. "
                               "Please try again in 19.77s. Upgrade to Dev Tier")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return GroqClient("k", "m", client=client), calls


def test_minute_limit_is_waited_out_with_a_plain_message_at_the_end(monkeypatch):
    sleeps = []
    monkeypatch.setattr("app.agents.llm.time.sleep", sleeps.append)
    client, calls = _minute_limited(5)
    assert client.generate("s", "u") == '{"blockers": []}'
    assert len(calls) == 6 and sleeps == [pytest.approx(20.77)] * 5
    client, _ = _minute_limited(99)
    with pytest.raises(AgentError, match="per-minute limit") as error:
        client.generate("s", "u")
    assert "Error code" not in str(error.value)


def test_finished_steps_are_reused_but_changed_documents_are_not(tmp_path, monkeypatch):
    monkeypatch.setattr(GroqClient, "cache", ReplyCache())
    kb = index(tmp_path, "reuse", n_txt="Waiting on approval.")
    client, calls = _minute_limited(0)
    BlockerAgent(kb, client).run()
    BlockerAgent(kb, client).run()
    assert len(calls) == 1
    index(tmp_path, "reuse", n_txt="Approval arrived.")
    BlockerAgent(kb, client).run()
    assert len(calls) == 2
    bad, bad_calls = _minute_limited(0, reply="not json")
    for _ in range(2):
        with pytest.raises(AgentError):
            RiskAgent(kb, bad).run()
    assert len(bad_calls) == 4                                  # invalid replies are never kept
