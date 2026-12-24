"""Run one or all agents. The risk agent receives the scope result when both run."""
from __future__ import annotations

import datetime as dt
import time

from app.agents.blocker_agent import BlockerAgent
from app.agents.llm import AgentError, LLMClient
from app.agents.risk_agent import RiskAgent
from app.agents.scope_agent import ScopeAgent
from app.agents.schemas import ScopeResult
from app.rag.pipeline import KnowledgeBase

AGENT_NAMES = ("scope", "risks", "blockers")


def run_agents(kb: KnowledgeBase, llm: LLMClient, which: str = "all",
               today: dt.date | None = None, scope: ScopeResult | None = None,
               pause: float = 0) -> dict:
    if which != "all" and which not in AGENT_NAMES:
        raise AgentError(f"Unknown agent '{which}'. Choose from: all, {', '.join(AGENT_NAMES)}")
    wanted = AGENT_NAMES if which == "all" else (which,)
    out: dict = {}
    scope_result = scope
    if "scope" in wanted:
        scope_result = ScopeAgent(kb, llm, today=today).run()
        out["scope"] = scope_result.model_dump()
    if "risks" in wanted:
        if out and pause > 0:
            time.sleep(pause)
        out["risks"] = RiskAgent(kb, llm, scope=scope_result, today=today).run().model_dump()
    if "blockers" in wanted:
        if out and pause > 0:
            time.sleep(pause)
        out["blockers"] = BlockerAgent(kb, llm, today=today).run().model_dump()
    return out
