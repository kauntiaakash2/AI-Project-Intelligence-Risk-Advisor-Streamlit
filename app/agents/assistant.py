"""Question answering with citations checked against retrieved project chunks."""
from __future__ import annotations

from pydantic import BaseModel, Field, ValidationError, model_validator

from app.agents.base import GROUNDING_RULES, _norm, _parse_json, clean_source
from app.agents.claims import unsupported_details
from app.agents.llm import AgentError, LLMClient
from app.config import get_settings
from app.rag.pipeline import KnowledgeBase


class Citation(BaseModel):
    source: str = Field(min_length=1)
    evidence: str = Field(min_length=1)


class Claim(BaseModel):
    text: str = Field(min_length=1)
    citations: list[Citation] = Field(default_factory=list)


class Answer(BaseModel):
    claims: list[Claim]

    @model_validator(mode="before")
    @classmethod
    def _single_answer(cls, data):
        """Some models still reply with one answer and shared citations. Check that as a single claim."""
        if isinstance(data, dict) and "claims" not in data and data.get("answer"):
            return {"claims": [{"text": data["answer"], "citations": data.get("citations") or []}]}
        return data


def _context(hits: list[dict]) -> str:
    return "\n\n".join(
        f"### {hit['metadata']['filename']} (chunk {hit['metadata']['chunk_index']})\n{hit['text']}"
        for hit in hits
    )


def answer_question(kb: KnowledgeBase, llm: LLMClient, question: str,
                    history: list[dict] | None = None) -> dict:
    history = (history or [])[-6:]
    previous_question = next((turn["content"] for turn in reversed(history)
                              if turn["role"] == "user"), "")
    search = f"{previous_question} {question}" if previous_question else question
    settings = get_settings()
    hits = kb.retrieve(search, settings.assistant_k)
    if not hits:
        return {"answer": "I couldn't find relevant uploaded documents for this question.",
                "citations": [], "grounded": False, "claims": [], "dropped_claims": 0}

    kept = []
    word_count = 0
    for hit in hits:
        words = len(hit["text"].split())
        if not kept or word_count + words <= settings.agent_max_context_words:
            kept.append(hit)
            word_count += words

    conversation = "\n".join(f"{turn['role']}: {turn['content']}" for turn in history)
    prompt = (
        "Answer the latest question using ONLY the retrieved project document context. "
        "Conversation history may clarify the question, but is not evidence. If the context does not "
        "answer it, return an empty claims list. Return ONLY JSON in this shape: "
        '{"claims":[{"text":"...","citations":[{"source":"filename","evidence":"exact quote"}]}]}. '
        "Put each factual statement in its own claim, in reading order, as one complete sentence. "
        "Give every claim its own word-for-word quotes. Every number, date and name in a claim must "
        "appear in that claim's quotes.\n\n"
        f"Conversation history:\n{conversation}\n\nQuestion: {question}\n\nContext:\n{_context(kept)}"
    )
    for attempt in range(2):
        raw = llm.generate(GROUNDING_RULES, prompt)
        try:
            result = Answer.model_validate(_parse_json(raw))
            break
        except (ValueError, ValidationError) as exc:
            if attempt:
                raise AgentError("Assistant did not return valid JSON after retry.") from exc
            prompt += "\n\nYour previous reply was invalid. Return only the requested JSON object."

    context = "\n".join(hit["text"] for hit in kept)
    claims = []
    for claim in result.claims:
        quotes = []
        for citation in claim.citations:
            source, quote = clean_source(citation.source), _norm(citation.evidence)
            if len(quote) >= 8 and any(hit["metadata"]["filename"] == source
                                       and quote in _norm(hit["text"]) for hit in kept):
                quotes.append({"source": source, "evidence": citation.evidence})
        if quotes and not unsupported_details(claim.text, quotes, context):
            claims.append({"text": claim.text.strip(), "citations": quotes})
    dropped = len(result.claims) - len(claims)
    if not claims:
        return {"answer": "I couldn't verify an answer in the uploaded documents.",
                "citations": [], "grounded": False, "claims": [], "dropped_claims": dropped}
    citations = []
    for claim in claims:
        citations += [quote for quote in claim["citations"] if quote not in citations]
    return {"answer": " ".join(claim["text"] for claim in claims), "citations": citations,
            "grounded": True, "claims": claims, "dropped_claims": dropped}
