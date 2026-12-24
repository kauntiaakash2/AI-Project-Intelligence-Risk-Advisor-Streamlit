import datetime as dt
import json
import re
from types import SimpleNamespace

import pytest

from app.agents import runner
from app.agents.llm import AgentError
from app.agents.risk_agent import RiskAgent
from app.agents.schemas import ScopeResult
from app.agents.scope_agent import ScopeAgent
from app.agents.blocker_agent import BlockerAgent
from app.rag.pipeline import KnowledgeBase


class FakeLLM:
    """Returns queued replies (or calls a function) and records every prompt."""
    def __init__(self, replies):
        self.replies, self.calls = replies, []

    def generate(self, system, prompt):
        self.calls.append((system, prompt))
        if callable(self.replies):
            return self.replies(system, prompt)
        return self.replies.pop(0)


@pytest.fixture
def kb(samples):
    k = KnowledgeBase("agents")
    for n in ["proposal.pdf", "srs.docx", "meeting_notes.txt", "tasks.csv"]:
        k.ingest_file(samples / n)
    return k


REAL = "Payment integration is explicitly out of scope for this release."
FAKE = "The project will also support cryptocurrency payments."


def test_evidence_verified_by_code_not_model(kb):
    reply = json.dumps({"out_of_scope": [
        {"description": "Payments", "evidence": REAL, "source": "proposal.pdf", "verified": True},
        {"description": "Crypto", "evidence": FAKE, "source": "proposal.pdf", "verified": True}]})
    result = ScopeAgent(kb, FakeLLM([reply])).run()
    flags = {i.description: i.verified for i in result.out_of_scope}
    assert flags == {"Payments": True, "Crypto": False}      # model's own "verified": true ignored


def test_fenced_json_accepted(kb):
    result = ScopeAgent(kb, FakeLLM(["```json\n{\"goals\": []}\n```"])).run()
    assert result.goals == []


def test_retry_once_on_invalid_json(kb):
    llm = FakeLLM(["not json at all", '{"goals": []}'])
    ScopeAgent(kb, llm).run()
    assert len(llm.calls) == 2
    assert "previous reply was invalid" in llm.calls[1][1]


def test_fails_after_second_invalid_reply(kb):
    with pytest.raises(AgentError):
        ScopeAgent(kb, FakeLLM(["nope", "still nope"])).run()


def test_schema_mismatch_triggers_retry(kb):
    llm = FakeLLM(['{"milestones": [{"due_date": "x"}]}', '{"milestones": []}'])   # name missing
    ScopeAgent(kb, llm).run()
    assert len(llm.calls) == 2


def test_empty_kb_makes_no_llm_call():
    llm = FakeLLM([])
    result = ScopeAgent(KnowledgeBase("empty"), llm).run()
    assert llm.calls == [] and result.not_found


def test_context_deduplicated_and_labelled(kb):
    llm = FakeLLM(['{}'])
    ScopeAgent(kb, llm).run()
    prompt = llm.calls[0][1]
    headers = re.findall(r"^### .+ \(chunk \d+\)$", prompt, flags=re.MULTILINE)
    assert headers and len(headers) == len(set(headers))
    assert "Today's date:" in prompt


def test_risk_agent_gets_date_and_scope(kb):
    scope = ScopeResult.model_validate({"milestones": [{"name": "Beta", "due_date": "15 December"}]})
    llm = FakeLLM(['{"risks": []}'])
    RiskAgent(kb, llm, scope=scope, today=dt.date(2026, 12, 1)).run()
    prompt = llm.calls[0][1]
    assert "2026-12-01" in prompt and "Beta" in prompt


def test_severity_normalised(kb):
    reply = json.dumps({"risks": [{"description": "x", "severity": "CRITICAL!!", "evidence": "", "source": ""}]})
    assert RiskAgent(kb, FakeLLM([reply])).run().risks[0].severity == "medium"


def test_blocker_agent_parses_all_sections(kb):
    reply = json.dumps({
        "action_items": [{"task": "Fix migration", "owner": "Riya", "due_date": "21 November",
                          "evidence": "Riya to fix the migration and share the API contract by 21 November.",
                          "source": "meeting_notes.txt"}],
        "pending_decisions": [{"description": "PostgreSQL vs SQLite", "evidence": "Decision pending: whether to use PostgreSQL or stay on SQLite for the beta.",
                               "source": "meeting_notes.txt"}]})
    r = BlockerAgent(kb, FakeLLM([reply])).run()
    assert r.action_items[0].owner == "Riya" and r.action_items[0].verified
    assert r.pending_decisions[0].verified


def test_runner_passes_scope_to_risks(kb):
    def reply(system, prompt):
        if "who is responsible for what" in prompt:
            return '{"milestones": [{"name": "Beta launch", "due_date": "15 December"}]}'
        if "risks to on-time delivery" in prompt:
            assert "Beta launch" in prompt
            return '{"risks": []}'
        return '{}'
    out = runner.run_agents(kb, FakeLLM(reply), "all")
    assert set(out) == {"scope", "risks", "blockers"}


def test_runner_unknown_agent(kb):
    with pytest.raises(AgentError):
        runner.run_agents(kb, FakeLLM([]), "nonsense")


def test_provider_selection(monkeypatch):
    from app.agents.llm import GroqClient, LLMConfigError, get_llm
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_fake")
    assert isinstance(get_llm(), GroqClient)
    monkeypatch.setenv("LLM_PROVIDER", "nonsense")
    with pytest.raises(LLMConfigError):
        get_llm()


class _FakeGroq:
    """Mimics groq.Groq().chat.completions.create(...)"""
    def __init__(self, fail_first=0):
        self.requests, self.fail_first = [], fail_first
        self.chat = type("C", (), {"completions": self})()

    def create(self, **kw):
        self.requests.append(kw)
        if len(self.requests) <= self.fail_first:
            raise RuntimeError("Error code: 429 - rate limit reached")
        msg = type("M", (), {"content": '{"goals": []}'})()
        return type("R", (), {"choices": [type("Ch", (), {"message": msg})()]})()


def test_groq_client_request_shape():
    from app.agents.llm import GroqClient
    fake = _FakeGroq()
    out = GroqClient("k", "openai/gpt-oss-120b", client=fake).generate("SYS", "USER")
    req = fake.requests[0]
    assert out == '{"goals": []}'
    assert req["response_format"] == {"type": "json_object"} and req["temperature"] == 0
    assert [m["role"] for m in req["messages"]] == ["system", "user"]


def test_groq_client_retries_rate_limit(monkeypatch):
    import app.agents.llm as llm_mod
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    fake = _FakeGroq(fail_first=1)
    assert llm_mod.GroqClient("k", "m", client=fake).generate("s", "u") == '{"goals": []}'
    assert len(fake.requests) == 2


def test_groq_daily_token_limit_stops_without_retry(monkeypatch):
    import app.agents.llm as llm_mod
    fake = _FakeGroq()
    def daily_limit(**kwargs):
        fake.requests.append(kwargs)
        raise RuntimeError("Error code: 429 - tokens per day (TPD): Limit 200000, "
                           "Used 198880, Requested 2774. Please try again in 11m54.528s.")
    fake.create = daily_limit
    monkeypatch.setattr(llm_mod.time, "sleep", lambda _: pytest.fail("daily limit must not retry"))

    with pytest.raises(AgentError, match=r"daily token limit.*11m54\.528s"):
        llm_mod.GroqClient("k", "openai/gpt-oss-120b", client=fake).generate("s", "u")
    assert len(fake.requests) == 1


def test_groq_client_gives_up_on_non_transient_error(monkeypatch):
    import app.agents.llm as llm_mod
    fake = _FakeGroq(fail_first=5)
    fake.create = lambda **kw: (_ for _ in ()).throw(RuntimeError("invalid api key"))
    with pytest.raises(AgentError):
        llm_mod.GroqClient("k", "m", client=fake).generate("s", "u")


def test_groq_invalid_key_is_reported_without_retry(monkeypatch):
    from app.agents.llm import GroqClient

    fake = _FakeGroq()
    def reject(**kwargs):
        fake.requests.append(kwargs)
        raise RuntimeError("Error code: 401 - invalid_api_key")
    fake.create = reject
    monkeypatch.setattr("app.agents.llm.time.sleep", lambda _: pytest.fail("401 must not retry"))

    with pytest.raises(AgentError, match="Add a valid key in AI settings"):
        GroqClient("bad-key", "m", client=fake).generate("s", "u")
    assert len(fake.requests) == 1


def test_groq_json_validation_failure_retries_without_delay(monkeypatch):
    from app.agents.llm import GroqClient

    fake = _FakeGroq()
    original_create = fake.create
    def fail_once(**kwargs):
        if not fake.requests:
            fake.requests.append(kwargs)
            raise RuntimeError("Error code: 400 - json_validate_failed: Failed to validate JSON")
        return original_create(**kwargs)
    fake.create = fail_once
    monkeypatch.setattr("app.agents.llm.time.sleep", lambda _: pytest.fail("JSON retry must not wait"))

    assert GroqClient("k", "m", client=fake).generate("s", "u") == '{"goals": []}'
    assert len(fake.requests) == 2


def test_groq_json_retries_change_the_request():
    from app.agents.base import _parse_json
    from app.agents.llm import GroqClient

    fake = _FakeGroq()
    original_create = fake.create
    def fail_in_json_mode(**kwargs):
        if "response_format" in kwargs:
            fake.requests.append(kwargs)
            raise RuntimeError("Error code: 400 - json_validate_failed")
        return original_create(**kwargs)
    fake.create = fail_in_json_mode

    GroqClient("k", "openai/gpt-oss-20b", client=fake).generate("s", "u")
    first, second, third = fake.requests
    assert first["temperature"] == 0 and "extra_body" not in first
    assert second["extra_body"] == {"reasoning_effort": "low"} and "response_format" in second
    assert "response_format" not in third
    assert _parse_json('Here it is: {"goals": []} Done.') == {"goals": []}


def test_groq_repeated_json_validation_failure_is_actionable(monkeypatch):
    from app.agents.llm import GroqClient

    fake = _FakeGroq()
    def reject(**kwargs):
        fake.requests.append(kwargs)
        raise RuntimeError("Error code: 400 - json_validate_failed")
    fake.create = reject
    monkeypatch.setattr("app.agents.llm.time.sleep", lambda _: pytest.fail("JSON retry must not wait"))

    with pytest.raises(AgentError, match="could not generate valid JSON"):
        GroqClient("k", "m", client=fake).generate("s", "u")
    assert len(fake.requests) == 3


def _retrieval_hit(chunk_id, filename, chunk_index, text, score):
    return {
        "chunk_id": chunk_id,
        "text": text,
        "score": score,
        "metadata": {"filename": filename, "chunk_index": chunk_index},
    }


def test_agent_context_trimming_uses_best_scores_and_keeps_one(monkeypatch, caplog):
    class RetrievalKB:
        def retrieve(self, query, k):
            return hits[query]

    hits = {
        "first": [
            _retrieval_hit("alpha", "z.txt", 0, "alpha words", 0.2),
            _retrieval_hit("beta", "a.txt", 0, "beta words", 0.8),
        ],
        "second": [
            _retrieval_hit("alpha", "z.txt", 0, "alpha words", 0.95),
            _retrieval_hit("beta", "a.txt", 0, "beta words", 0.1),
        ],
    }
    agent = ScopeAgent(RetrievalKB(), FakeLLM([]), k_per_query=10)
    agent.queries = ["first", "second"]
    monkeypatch.setenv("AGENT_MAX_CONTEXT_WORDS", "2")

    kept = agent.gather_context()

    assert [hit["chunk_id"] for hit in kept] == ["alpha"]
    assert "Context trimmed: kept 1 of 2 chunks" in caplog.text

    monkeypatch.setenv("AGENT_MAX_CONTEXT_WORDS", "1")
    assert len(agent.gather_context()) == 1


def test_agent_context_with_generous_budget_drops_nothing(monkeypatch, caplog):
    class RetrievalKB:
        def retrieve(self, query, k):
            return hits[query]

    hits = {
        "first": [
            _retrieval_hit("alpha", "z.txt", 0, "alpha words", 0.2),
            _retrieval_hit("beta", "a.txt", 0, "beta words", 0.8),
        ],
        "second": [
            _retrieval_hit("alpha", "z.txt", 0, "alpha words", 0.95),
            _retrieval_hit("beta", "a.txt", 0, "beta words", 0.1),
        ],
    }
    agent = ScopeAgent(RetrievalKB(), FakeLLM([]), k_per_query=10)
    agent.queries = ["first", "second"]
    monkeypatch.setenv("AGENT_MAX_CONTEXT_WORDS", "100")

    kept = agent.gather_context()

    assert [hit["chunk_id"] for hit in kept] == ["beta", "alpha"]
    assert "Context trimmed" not in caplog.text


def test_agent_context_word_budget_defaults_to_1200(monkeypatch):
    from app.config import get_settings

    monkeypatch.delenv("AGENT_MAX_CONTEXT_WORDS", raising=False)

    monkeypatch.delenv("AGENT_K_PER_QUERY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.delenv("INSIGHTS_AGENT_PAUSE_SECONDS", raising=False)
    settings = get_settings()
    assert settings.agent_max_context_words == 1200
    assert settings.agent_k_per_query == 3
    assert settings.groq_model == "openai/gpt-oss-120b"
    assert settings.insights_agent_pause_seconds == 0


def test_groq_413_error_is_not_retried(monkeypatch):
    from app.agents.llm import GroqClient

    fake = _FakeGroq()

    def too_large(**request):
        fake.requests.append(request)
        raise RuntimeError("Error code: 413 Request too large; requested 9340 tokens")

    fake.create = too_large
    monkeypatch.setattr("app.agents.llm.time.sleep", lambda _: pytest.fail("413 must not retry"))

    with pytest.raises(AgentError) as exc_info:
        GroqClient("k", "test-model", client=fake).generate("s", "u")

    assert len(fake.requests) == 1
    assert str(exc_info.value) == (
        "The request is larger than your token-per-minute limit for model test-model. "
        "Lower AGENT_MAX_CONTEXT_WORDS or AGENT_K_PER_QUERY in the app's settings, or choose a model "
        "with a higher limit."
    )


def test_groq_retry_after_header_controls_rate_limit_delay(monkeypatch):
    from app.agents.llm import GroqClient

    fake = _FakeGroq()
    sleeps = []

    def rate_limited_once(**request):
        if not fake.requests:
            fake.requests.append(request)
            error = RuntimeError("429 rate limit reached")
            error.response = SimpleNamespace(headers={"retry-after": "7"})
            raise error
        return _FakeGroq.create(fake, **request)

    fake.create = rate_limited_once
    monkeypatch.setattr("app.agents.llm.time.sleep", sleeps.append)

    result = GroqClient("k", "m", client=fake).generate("s", "u")

    assert result == '{"goals": []}'
    assert len(fake.requests) == 2
    assert sleeps == [7]


def test_groq_rate_limit_without_retry_after_uses_5_then_20(monkeypatch):
    from app.agents.llm import GroqClient

    fake = _FakeGroq(fail_first=2)
    sleeps = []
    monkeypatch.setattr("app.agents.llm.time.sleep", sleeps.append)

    assert GroqClient("k", "m", client=fake).generate("s", "u") == '{"goals": []}'
    assert len(fake.requests) == 3
    assert sleeps == [5, 20]
