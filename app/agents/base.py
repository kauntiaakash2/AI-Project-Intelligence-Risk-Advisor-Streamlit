"""Shared agent loop: retrieve -> prompt -> LLM -> parse -> validate -> verify evidence."""
from __future__ import annotations

import datetime as dt
import json
import logging
import re
import time
from typing import ClassVar

from pydantic import BaseModel, ValidationError

from app.agents.llm import AgentError, LLMClient, ReplyCache
from app.agents.schemas import AgentResult, Coverage, EvidenceItem
from app.agents.task_rows import TaskRow, task_rows
from app.config import get_settings
from app.rag.pipeline import KnowledgeBase

GROUNDING_RULES = """You analyse project documents for a software team.
Rules you must follow:
1. Use ONLY the provided context. Never use outside knowledge or assumptions.
2. Every item you return must include "evidence": an exact, word-for-word quote copied from the context
   (a sentence or a clause, not a paraphrase), and "source": the filename shown in the context header.
3. If something is not stated in the context, leave it out and list it under "not_found". Do not guess.
4. Do not repeat the same fact twice. Merge duplicates.
5. Return ONLY one JSON object matching the requested format. No markdown, no commentary."""

logger = logging.getLogger(__name__)


_TYPOGRAPHY = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2010": "-",
                             "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2212": "-"})


def _norm(s: str) -> str:
    """Ignore case, spacing and typographic quotes or dashes, which models often change when quoting."""
    return re.sub(r"\s+", " ", s.translate(_TYPOGRAPHY)).strip().lower()


def clean_source(source: str) -> str:
    """Models sometimes copy the whole context header: 'notes.txt (chunk 0)'."""
    return re.sub(r"^#+\s*|\s*\(chunk \d+\)\s*$", "", source.strip())


def quotes_row(evidence: str, text: str) -> bool:
    """True if the quote is whole cells of one task-list row, in order, with other cells left out."""
    cells = [cell for part in re.split(r"\[?(?:\.{3}|\u2026)\]?", evidence)
             for cell in map(_norm, part.split(" | ")) if cell.strip(" |")]
    if len(cells) < 2:
        return False
    for line in text.splitlines():
        row = iter(_norm(cell) for cell in line.split(" | "))
        if all(any(cell.strip(" |") == value for value in row) for cell in cells):
            return True
    return False


def _parse_json(raw: str) -> dict:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE)
    try:
        data = json.loads(raw)
    except ValueError:                                  # tolerate text around the object
        start, end = raw.find("{"), raw.rfind("}")
        if start < 0 or end < start:
            raise
        data = json.loads(raw[start:end + 1])
    if not isinstance(data, dict):
        raise ValueError("top-level JSON must be an object")
    return data


class BaseAgent:
    name: ClassVar[str]
    result_model: ClassVar[type[AgentResult]]
    queries: ClassVar[list[str]]
    task: ClassVar[str]              # what to extract
    output_format: ClassVar[str]     # example JSON shown to the model

    def __init__(self, kb: KnowledgeBase, llm: LLMClient,
                 k_per_query: int | None = None, today: dt.date | None = None):
        self.kb, self.llm = kb, llm
        self.k = k_per_query or get_settings().agent_k_per_query
        self.today = today or dt.date.today()

    # ---- retrieval ----
    def _ranked(self, k: int | None = None) -> list[dict]:
        seen: dict[str, dict] = {}
        for q in self.queries:
            for hit in self.kb.retrieve(q, k or self.k):
                current = seen.get(hit["chunk_id"])
                if current is None or hit["score"] > current["score"]:
                    seen[hit["chunk_id"]] = hit
        return sorted(seen.values(), key=lambda hit: hit["score"], reverse=True)

    @staticmethod
    def _take(candidates: list[dict]) -> tuple[list[dict], list[dict]]:
        """Split candidates into those that fit one prompt and the rest."""
        word_budget = get_settings().agent_max_context_words
        kept, rest = [], []
        used_words = 0
        for hit in candidates:
            chunk_words = len(hit["text"].split())
            if not kept or used_words + chunk_words <= word_budget:
                kept.append(hit)
                used_words += chunk_words
            else:
                rest.append(hit)
        kept.sort(key=lambda hit: (hit["metadata"]["filename"], hit["metadata"]["chunk_index"]))
        return kept, rest

    def gather_context(self) -> list[dict]:
        """The best-matching chunks that fit a single prompt."""
        candidates = self._ranked()
        kept, rest = self._take(candidates)
        if rest:
            logger.warning("Context trimmed: kept %s of %s chunks", len(kept), len(candidates))
        return kept

    def gather_batches(self, chunks: list[dict]) -> list[list[dict]]:
        """Best matches first, then every other chunk by relevance, in up to AGENT_MAX_BATCHES prompts."""
        remaining = list({hit["chunk_id"]: hit for hit in
                          [*self._ranked(), *self._ranked(len(chunks)), *chunks]}.values())
        batches = []
        while remaining and len(batches) < max(1, get_settings().agent_max_batches):
            batch, remaining = self._take(remaining)
            batches.append(batch)
        if remaining:
            logger.warning("%s: %s of %s chunks not read", self.name, len(remaining), len(chunks))
        return batches

    @staticmethod
    def format_context(hits: list[dict]) -> str:
        blocks = []
        for h in hits:
            md = h["metadata"]
            blocks.append(f"### {md['filename']} (chunk {md['chunk_index']})\n{h['text']}")
        return "\n\n".join(blocks)

    # ---- prompting ----
    def extra_context(self) -> str:
        return ""

    def build_prompt(self, context: str) -> str:
        extra = self.extra_context()
        return (
            f"Today's date: {self.today.isoformat()}\n\n"
            f"TASK:\n{self.task}\n\n"
            f"OUTPUT FORMAT (JSON):\n{self.output_format}\n\n"
            + (f"ADDITIONAL INFORMATION:\n{extra}\n\n" if extra else "")
            + f"CONTEXT (project documents):\n{context}"
        )

    # ---- verification ----
    def _verify(self, result: BaseModel, hits: list[dict]) -> None:
        sources = [(h["metadata"]["filename"], _norm(h["text"])) for h in hits]
        for value in result.__dict__.values():
            if not isinstance(value, list):
                continue
            for item in value:
                if isinstance(item, EvidenceItem):
                    item.source = clean_source(item.source)
                    ev = _norm(item.evidence)
                    item.origin = "model"
                    item.verified = len(ev) >= 8 and any(
                        item.source == filename and ev in text for filename, text in sources
                    ) or any(item.source == h["metadata"]["filename"] and quotes_row(item.evidence, h["text"])
                             for h in hits if h["metadata"].get("source_type") == "csv")

    # ---- merging ----
    @staticmethod
    def _merge(results: list[AgentResult]) -> AgentResult:
        """Join batch results. Overlapping chunks can report one fact twice; keep the verified copy."""
        if len(results) == 1:
            return results[0]
        merged = type(results[0])()
        fields = [name for name in type(merged).model_fields if name not in ("not_found", "coverage")]
        for field in fields:
            kept: list[tuple[int, EvidenceItem]] = []
            for number, result in enumerate(results):
                for item in getattr(result, field):
                    body = item.model_dump(exclude={"evidence", "source", "verified", "origin"})
                    quote = (item.source, _norm(item.evidence))
                    twin = next((i for i, (batch, other) in enumerate(kept) if batch != number and (
                        (quote[1] and quote == (other.source, _norm(other.evidence)))
                        or _norm(str(body)) == _norm(str(other.model_dump(
                            exclude={"evidence", "source", "verified", "origin"}))))), None)
                    if twin is None:
                        kept.append((number, item))
                    elif item.verified and not kept[twin][1].verified:
                        kept[twin] = (number, item)
            setattr(merged, field, [item for _, item in kept])
        # One batch cannot say what the others lack, so only keep gaps that hold for all of them.
        common = set.intersection(*({_norm(text) for text in r.not_found} for r in results))
        merged.not_found = [text for text in results[0].not_found if _norm(text) in common]
        merged.not_found += [f"No {field.replace('_', ' ')} found in the text that was read."
                             for field in fields if not getattr(merged, field)]
        return merged

    def add_rule_findings(self, result: AgentResult, rows: list[TaskRow]) -> None:
        """Hook: add findings that code can read directly from task-list rows."""

    # ---- main entry ----
    used_saved_reply = False

    def _run_batch(self, hits: list[dict]) -> AgentResult:
        prompt = self.build_prompt(self.format_context(hits))
        error_note = ""
        cache = getattr(self.llm, "cache", None)
        cache = cache if isinstance(cache, ReplyCache) else None
        key = (getattr(self.llm, "model", ""), self.name, prompt)
        saved = cache.get(key) if cache is not None else None
        for attempt in range(2):                       # one retry on bad JSON / schema mismatch
            raw = saved or self.llm.generate(GROUNDING_RULES, prompt + error_note)
            try:
                result = self.result_model.model_validate(_parse_json(raw))
                if cache is not None and saved is None:
                    cache.add(key, raw)
                self.used_saved_reply = saved is not None
                break
            except (ValueError, ValidationError) as exc:
                error_note = (f"\n\nYour previous reply was invalid ({str(exc)[:300]}). "
                              "Reply again with ONLY valid JSON in the requested format.")
        else:
            raise AgentError(f"{self.name}: model did not return valid JSON after retry.")
        self._verify(result, hits)
        return result

    def run(self) -> AgentResult:
        chunks = self.kb.chunks()
        if not chunks:
            return self.result_model(not_found=["No documents have been indexed for this project."])

        batches = self.gather_batches(chunks)
        results = []
        for batch in batches:
            pause = get_settings().insights_agent_pause_seconds
            if results and pause > 0 and not self.used_saved_reply:
                time.sleep(pause)
            results.append(self._run_batch(batch))
        result = self._merge(results)

        rows = task_rows(chunks)
        self.add_rule_findings(result, rows)
        used = sum(len(batch) for batch in batches)
        result.coverage = Coverage(chunks_used=used, chunks_total=len(chunks),
                                   task_rows_checked=len(rows), partial=used < len(chunks))
        return result
