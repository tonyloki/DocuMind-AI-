"""Core RAG orchestration for DocuMind AI.

Implements semantic, BM25 keyword, and hybrid Reciprocal Rank Fusion (RRF)
retrieval with optional Cross-Encoder reranking, conversational memory,
source citations, and irrelevant-question abstention.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from langchain_core.documents import Document

from config import (
    DEFAULT_MIN_RELEVANCE_SCORE,
    DEFAULT_RERANK_TOP_N,
    DEFAULT_RRF_K,
    DEFAULT_SEMANTIC_MIN_SCORE,
    DEFAULT_TOP_K,
    MAX_MEMORY_TURNS,
    RETRIEVAL_MODES,
)
from prompts.prompt import CONDENSE_QUESTION_PROMPT, RAG_PROMPT
from services.bm25_store import BM25Retriever
from services.llm import LLM
from services.reranker import Reranker
from services.vector_db import VectorDB
from utils.logging_utils import get_logger, sanitize_error_message

logger = get_logger("rag")

NO_ANSWER_MESSAGE = (
    "I could not find sufficient information in the uploaded documents to answer this question. "
    "Please try rephrasing your question or upload a document covering this topic."
)


@dataclass
class RetrievalCandidate:
    """Represents a single retrieved chunk with transparent multi-stage scores."""

    doc: Document
    semantic_score: float | None = None
    semantic_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    final_rank: int = 0
    retrieval_sources: list[str] = field(default_factory=list)

    @property
    def citation_label(self) -> str:
        source = str(self.doc.metadata.get("source", "Unknown PDF"))
        page = self.doc.metadata.get("page")
        if page is not None:
            return f"{source} — Page {page}"
        return source

    @property
    def inline_tag(self) -> str:
        source = str(self.doc.metadata.get("source", "Unknown PDF"))
        page = self.doc.metadata.get("page")
        if page is not None:
            return f"[Source: {source}, p.{page}]"
        return f"[Source: {source}]"

    def to_dict(self) -> dict[str, Any]:
        return {
            "final_rank": self.final_rank,
            "source": str(self.doc.metadata.get("source", "Unknown PDF")),
            "page": self.doc.metadata.get("page"),
            "chunk_id": str(self.doc.metadata.get("chunk_id", "")),
            "citation": self.citation_label,
            "semantic_score": self.semantic_score,
            "bm25_score": self.bm25_score,
            "rrf_score": round(self.rrf_score, 6),
            "rerank_score": self.rerank_score,
            "retrieval_sources": self.retrieval_sources,
            "content": self.doc.page_content,
        }


def _chunk_key(doc: Document) -> str:
    chunk_id = doc.metadata.get("chunk_id")
    if chunk_id:
        return str(chunk_id)
    return f"{doc.metadata.get('source', '')}|{doc.metadata.get('page', '')}|{doc.page_content[:120]}"


def format_chat_history(history: list[dict[str, str]] | None, max_turns: int = MAX_MEMORY_TURNS) -> str:
    if not history:
        return "None"
    trimmed = history[-(max_turns * 2) :]
    lines: list[str] = []
    for msg in trimmed:
        role = str(msg.get("role", "user")).capitalize()
        content = str(msg.get("content", "")).strip()
        if content:
            if len(content) > 600:
                content = content[:600] + "..."
            lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "None"


def format_context_for_prompt(candidates: list[RetrievalCandidate]) -> str:
    blocks: list[str] = []
    for idx, cand in enumerate(candidates, start=1):
        blocks.append(f"--- Excerpt {idx} {cand.inline_tag} ---\n{cand.doc.page_content}")
    return "\n\n".join(blocks)


class HybridRetriever:
    """Supports semantic, BM25 keyword, and hybrid RRF retrieval with optional Cross-Encoder reranking."""

    def __init__(
        self,
        vector_db: VectorDB,
        documents: list[Document] | None = None,
        *,
        reranker: Reranker | None = None,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> None:
        self.vector_db = vector_db
        self.rrf_k = rrf_k
        self._reranker = reranker
        self._documents: list[Document] = (
            list(documents) if documents is not None else self.vector_db.get_all_documents()
        )
        self._bm25_global = BM25Retriever(self._documents)

    def refresh(self) -> None:
        self._documents = self.vector_db.get_all_documents()
        self._bm25_global = BM25Retriever(self._documents)

    def _get_reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = Reranker()
        return self._reranker

    def retrieve(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        top_k: int = DEFAULT_TOP_K,
        rerank_top_n: int = DEFAULT_RERANK_TOP_N,
        use_reranker: bool = True,
        source_filter: str | None = None,
    ) -> list[RetrievalCandidate]:
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            raise ValueError("Query cannot be empty.")

        norm_mode = mode.strip().lower()
        if norm_mode not in RETRIEVAL_MODES:
            raise ValueError(f"Unsupported retrieval mode '{mode}'. Choose from: {', '.join(RETRIEVAL_MODES)}.")

        if top_k < 1 or top_k > 30:
            raise ValueError("top_k must be between 1 and 30.")
        if rerank_top_n < 1 or rerank_top_n > top_k:
            rerank_top_n = min(max(1, rerank_top_n), top_k)

        if self.vector_db.count() == 0:
            return []

        merged: dict[str, RetrievalCandidate] = {}

        if norm_mode in ("semantic", "hybrid"):
            sem_hits = self.vector_db.similarity_search_with_relevance(
                cleaned_query,
                k=top_k,
                source_filter=source_filter,
            )
            for rank, (doc, score) in enumerate(sem_hits, start=1):
                key = _chunk_key(doc)
                cand = merged.setdefault(key, RetrievalCandidate(doc=doc))
                cand.semantic_score = score
                cand.semantic_rank = rank
                if "semantic" not in cand.retrieval_sources:
                    cand.retrieval_sources.append("semantic")
                cand.rrf_score += 1.0 / (self.rrf_k + rank)

        if norm_mode in ("bm25", "hybrid"):
            if source_filter and source_filter != "All Files":
                filtered_docs = [
                    d for d in self._documents if d.metadata.get("source") == source_filter
                ]
                bm25_engine = BM25Retriever(filtered_docs)
            else:
                bm25_engine = self._bm25_global

            bm25_hits = bm25_engine.search(cleaned_query, k=top_k)
            for rank, (doc, score) in enumerate(bm25_hits, start=1):
                key = _chunk_key(doc)
                cand = merged.setdefault(key, RetrievalCandidate(doc=doc))
                cand.bm25_score = score
                cand.bm25_rank = rank
                if "bm25" not in cand.retrieval_sources:
                    cand.retrieval_sources.append("bm25")
                cand.rrf_score += 1.0 / (self.rrf_k + rank)

        if not merged:
            return []

        candidates = list(merged.values())
        if norm_mode == "semantic":
            candidates.sort(key=lambda c: c.semantic_score or 0.0, reverse=True)
        elif norm_mode == "bm25":
            candidates.sort(key=lambda c: c.bm25_score or 0.0, reverse=True)
        else:
            candidates.sort(key=lambda c: c.rrf_score, reverse=True)

        pool = candidates[: max(top_k, rerank_top_n)]

        if use_reranker and len(pool) > 0:
            reranker = self._get_reranker()
            scored = reranker.rerank_with_scores(
                query=cleaned_query,
                documents=[c.doc for c in pool],
                top_n=rerank_top_n,
            )
            by_key = {_chunk_key(c.doc): c for c in pool}
            final_list: list[RetrievalCandidate] = []
            for rank, (doc, r_score) in enumerate(scored, start=1):
                cand = by_key[_chunk_key(doc)]
                cand.rerank_score = r_score
                cand.final_rank = rank
                final_list.append(cand)
            return final_list

        trimmed = pool[:rerank_top_n]
        for rank, cand in enumerate(trimmed, start=1):
            cand.final_rank = rank
        return trimmed


class RAGService:
    """End-to-end conversational RAG pipeline with citations and relevance gating."""

    def __init__(
        self,
        vector_db: VectorDB,
        *,
        reranker: Reranker | None = None,
        llm: Any | None = None,
        llm_model: str | None = None,
    ) -> None:
        self.vector_db = vector_db
        self.retriever = HybridRetriever(vector_db, reranker=reranker)
        self._llm = llm
        self._llm_model = llm_model

    def refresh_index(self) -> None:
        self.retriever.refresh()

    def _get_llm(self) -> Any:
        if self._llm is None:
            self._llm = LLM.load(model_name=self._llm_model)
        return self._llm

    def rewrite_followup(
        self,
        question: str,
        chat_history: list[dict[str, str]] | None,
    ) -> str:
        formatted = format_chat_history(chat_history)
        if formatted == "None":
            return question.strip()

        try:
            llm = self._get_llm()
            messages = CONDENSE_QUESTION_PROMPT.format_messages(
                chat_history=formatted,
                input=question.strip(),
            )
            response = llm.invoke(messages)
            rewritten = str(getattr(response, "content", "") or "").strip()
            if rewritten:
                logger.info("Rewrote follow-up '%s' -> '%s'", question[:80], rewritten[:80])
                return rewritten
        except Exception as exc:
            logger.warning("Follow-up condensation skipped (%s)", sanitize_error_message(exc))
        return question.strip()

    @staticmethod
    def assess_relevance(
        candidates: list[RetrievalCandidate],
        *,
        mode: str,
        use_reranker: bool,
        min_rerank_score: float = DEFAULT_MIN_RELEVANCE_SCORE,
        min_semantic_score: float = DEFAULT_SEMANTIC_MIN_SCORE,
    ) -> tuple[bool, str]:
        if not candidates:
            return False, "No matching chunks were retrieved from the indexed documents."

        top = candidates[0]
        if use_reranker and top.rerank_score is not None:
            if top.rerank_score < min_rerank_score:
                return (
                    False,
                    f"Top cross-encoder score ({top.rerank_score:.2f}) fell below threshold ({min_rerank_score:.2f}).",
                )
            return True, f"Relevant match (cross-encoder score {top.rerank_score:.2f})."

        if mode in ("semantic", "hybrid") and top.semantic_score is not None:
            if top.semantic_score < min_semantic_score:
                return (
                    False,
                    f"Top semantic similarity ({top.semantic_score:.2f}) fell below threshold ({min_semantic_score:.2f}).",
                )
            return True, f"Relevant match (semantic similarity {top.semantic_score:.2f})."

        if mode == "bm25" and (top.bm25_score or 0.0) <= 0.0:
            return False, "No keyword overlap was found via BM25."

        return True, "Relevant candidates found."

    @staticmethod
    def extract_citations(candidates: list[RetrievalCandidate]) -> list[dict[str, Any]]:
        citations: list[dict[str, Any]] = []
        seen: set[tuple[str, Any]] = set()
        for cand in candidates:
            source = str(cand.doc.metadata.get("source", "Unknown PDF"))
            page = cand.doc.metadata.get("page")
            key = (source, page)
            if key not in seen:
                seen.add(key)
                citations.append(
                    {
                        "source": source,
                        "page": page,
                        "label": cand.citation_label,
                        "inline_tag": cand.inline_tag,
                        "best_score": cand.rerank_score
                        if cand.rerank_score is not None
                        else cand.semantic_score
                        if cand.semantic_score is not None
                        else cand.bm25_score,
                    }
                )
        return citations

    def answer_question(
        self,
        question: str,
        *,
        chat_history: list[dict[str, str]] | None = None,
        mode: str = "hybrid",
        top_k: int = DEFAULT_TOP_K,
        rerank_top_n: int = DEFAULT_RERANK_TOP_N,
        use_reranker: bool = True,
        source_filter: str | None = None,
        min_rerank_score: float = DEFAULT_MIN_RELEVANCE_SCORE,
    ) -> dict[str, Any]:
        cleaned_q = (question or "").strip()
        if not cleaned_q:
            raise ValueError("Please enter a non-empty question.")

        start_total = time.perf_counter()

        standalone_query = cleaned_q
        if chat_history and self._llm is not None:
            standalone_query = self.rewrite_followup(cleaned_q, chat_history)
        elif chat_history:
            try:
                self._get_llm()
                standalone_query = self.rewrite_followup(cleaned_q, chat_history)
            except EnvironmentError:
                standalone_query = cleaned_q

        t_ret = time.perf_counter()
        candidates = self.retriever.retrieve(
            standalone_query,
            mode=mode,
            top_k=top_k,
            rerank_top_n=rerank_top_n,
            use_reranker=use_reranker,
            source_filter=source_filter,
        )
        retrieval_ms = (time.perf_counter() - t_ret) * 1000.0

        is_relevant, relevance_reason = self.assess_relevance(
            candidates,
            mode=mode,
            use_reranker=use_reranker,
            min_rerank_score=min_rerank_score,
        )

        if not is_relevant:
            total_ms = (time.perf_counter() - start_total) * 1000.0
            return {
                "question": cleaned_q,
                "standalone_query": standalone_query,
                "answer": NO_ANSWER_MESSAGE,
                "abstained": True,
                "relevance_reason": relevance_reason,
                "citations": [],
                "context": [c.to_dict() for c in candidates],
                "mode": mode,
                "use_reranker": use_reranker,
                "top_k": top_k,
                "rerank_top_n": rerank_top_n,
                "timings_ms": {
                    "retrieval": round(retrieval_ms, 1),
                    "generation": 0.0,
                    "total": round(total_ms, 1),
                },
            }

        t_gen = time.perf_counter()
        context_text = format_context_for_prompt(candidates)
        history_text = format_chat_history(chat_history)
        messages = RAG_PROMPT.format_messages(
            context=context_text,
            chat_history=history_text,
            input=cleaned_q,
        )
        llm = self._get_llm()
        response = llm.invoke(messages)
        answer_text = str(getattr(response, "content", "") or "").strip()
        if not answer_text:
            answer_text = NO_ANSWER_MESSAGE
        generation_ms = (time.perf_counter() - t_gen) * 1000.0
        total_ms = (time.perf_counter() - start_total) * 1000.0

        abstained = "could not find sufficient information" in answer_text.lower()
        citations = [] if abstained else self.extract_citations(candidates)

        return {
            "question": cleaned_q,
            "standalone_query": standalone_query,
            "answer": answer_text,
            "abstained": abstained,
            "relevance_reason": relevance_reason,
            "citations": citations,
            "context": [c.to_dict() for c in candidates],
            "mode": mode,
            "use_reranker": use_reranker,
            "top_k": top_k,
            "rerank_top_n": rerank_top_n,
            "timings_ms": {
                "retrieval": round(retrieval_ms, 1),
                "generation": round(generation_ms, 1),
                "total": round(total_ms, 1),
            },
        }
