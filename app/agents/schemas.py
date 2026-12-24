"""Output schemas for the three agents. Every item carries evidence + source.

`verified` is NOT set by the LLM: code sets it after checking that the evidence quote
really appears in the retrieved context (see BaseAgent._verify).
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, field_validator


class EvidenceItem(BaseModel):
    evidence: str = ""          # verbatim quote from the documents
    source: str = ""            # filename the quote came from
    verified: bool = False      # set by code, never by the model
    origin: str = "model"       # "rule" when code found the item in a task list; set by code


class Coverage(BaseModel):
    """How much of the project the agent actually read. Set by code."""
    chunks_used: int = 0
    chunks_total: int = 0
    task_rows_checked: int = 0  # task-list rows checked by rules, whatever the model read
    partial: bool = False


class AgentResult(BaseModel):
    not_found: list[str] = Field(default_factory=list)
    coverage: Optional[Coverage] = None


def _norm_level(v: str) -> str:
    v = str(v).strip().lower()
    return v if v in {"high", "medium", "low"} else "medium"


# ----- Scope & Deliverable agent -----
class Goal(EvidenceItem):
    description: str


class Milestone(EvidenceItem):
    name: str
    due_date: Optional[str] = None      # as written in the document


class Deliverable(EvidenceItem):
    name: str
    description: Optional[str] = None


class Responsibility(EvidenceItem):
    person: str
    role_or_task: str


class ScopeResult(AgentResult):
    goals: list[Goal] = Field(default_factory=list)
    milestones: list[Milestone] = Field(default_factory=list)
    deliverables: list[Deliverable] = Field(default_factory=list)
    out_of_scope: list[Goal] = Field(default_factory=list)
    responsibilities: list[Responsibility] = Field(default_factory=list)


# ----- Risk & Forecast agent -----
class Risk(EvidenceItem):
    description: str
    category: str = "other"             # schedule | dependency | resource | scope | technical | other
    severity: str = "medium"            # high | medium | low
    forecast: Optional[str] = None      # likely delivery impact if unaddressed
    suggested_mitigation: Optional[str] = None

    @field_validator("category", mode="before")
    @classmethod
    def _cat(cls, v):
        v = str(v).strip().lower()
        return v if v in {"schedule", "dependency", "resource", "scope", "technical"} else "other"

    @field_validator("severity", mode="before")
    @classmethod
    def _sev(cls, v):
        return _norm_level(v)


class RiskResult(AgentResult):
    risks: list[Risk] = Field(default_factory=list)


# ----- Blocker & Action Item agent -----
class ActionItem(EvidenceItem):
    task: str
    owner: Optional[str] = None
    due_date: Optional[str] = None
    status: Optional[str] = None


class Blocker(EvidenceItem):
    description: str
    affected_work: Optional[str] = None
    owner: Optional[str] = None


class PendingDecision(EvidenceItem):
    description: str
    needs_input_from: Optional[str] = None


class BlockerResult(AgentResult):
    action_items: list[ActionItem] = Field(default_factory=list)
    blockers: list[Blocker] = Field(default_factory=list)
    pending_decisions: list[PendingDecision] = Field(default_factory=list)


# ----- Generated project documents -----
class UserStory(EvidenceItem):
    story: str
    acceptance_criteria: list[str] = Field(default_factory=list)


class RiskRegisterEntry(EvidenceItem):
    risk: str
    impact: Optional[str] = None
    mitigation: Optional[str] = None
    owner: Optional[str] = None


class DocumentationResult(AgentResult):
    user_stories: list[UserStory] = Field(default_factory=list)
    risk_register: list[RiskRegisterEntry] = Field(default_factory=list)
    action_items: list[ActionItem] = Field(default_factory=list)
