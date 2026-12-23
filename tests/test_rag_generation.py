"""Tests for conversational memory, citations, irrelevant-query guarding, and Groq error handling."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from services.llm import LLM
from services.rag import NO_ANSWER_MESSAGE, RAGService
from services.reranker import Reranker
from services.vector_db import VectorDB


class _FakeLLM:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def invoke(self, messages):
        prompt_text = "\n".join(str(m.content) for m in messages)
        self.calls.append(prompt_text)
        if "Standalone question:" in prompt_text:
            return SimpleNamespace(content="What is the Severity 1 incident acknowledgement SLA?")
        return SimpleNamespace(
            content=(
                "Severity 1 incidents must be acknowledged within 15 minutes, with an executive "
                "briefing within 1 hour [Source: cloud_security_architecture.pdf, p.2]."
            )
        )


def test_answer_citations_and_followup_memory(indexed_sample_db: VectorDB) -> None:
    fake_llm = _FakeLLM()
    rag = RAGService(indexed_sample_db, reranker=Reranker(), llm=fake_llm)

    history = [
        {"role": "user", "content": "Tell me about Cloud Security incident response SLAs."},
        {"role": "assistant", "content": "It defines Severity 1 and Severity 2 acknowledgement SLAs."},
    ]
    res = rag.answer_question(
        "What is the first one's acknowledgement time?",
        chat_history=history,
        mode="hybrid",
        top_k=8,
        rerank_top_n=3,
        use_reranker=True,
    )

    assert res["abstained"] is False
    assert res["standalone_query"] == "What is the Severity 1 incident acknowledgement SLA?"
    assert "15 minutes" in res["answer"]
    assert any(
        c["source"] == "cloud_security_architecture.pdf" and c["page"] == 2
        for c in res["citations"]
    )
    assert len(res["context"]) == 3


def test_irrelevant_question_abstains_gracefully(indexed_sample_db: VectorDB) -> None:
    fake_llm = _FakeLLM()
    rag = RAGService(indexed_sample_db, reranker=Reranker(), llm=fake_llm)

    res = rag.answer_question(
        "What is the recipe for baking a classic sourdough pizza crust?",
        mode="hybrid",
        top_k=8,
        rerank_top_n=3,
        use_reranker=True,
        min_rerank_score=-3.5,
    )
    assert res["abstained"] is True
    assert res["answer"] == NO_ANSWER_MESSAGE
    assert res["citations"] == []
    assert fake_llm.calls == []


def test_missing_groq_key_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(EnvironmentError, match="GROQ_API_KEY"):
        LLM.load()
