"""Prompt templates for DocuMind AI grounded generation and follow-up rewriting.

Incorporates conversation history to resolve follow-up references, enforces
inline citations (`[Source: filename.pdf, p.X]`), and instructs the model to
abstain when retrieved context does not support an answer.
"""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

CONDENSE_QUESTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Given the recent conversation history and the user's latest follow-up message, "
            "rewrite the latest message into a concise, standalone question that can be used "
            "to retrieve relevant passages from uploaded documents. "
            "Preserve exact technical terms, names, and numbers. "
            "If the message is already standalone, return it unchanged. "
            "Return ONLY the rewritten question with no preamble.",
        ),
        (
            "human",
            "Conversation history:\n{chat_history}\n\nLatest message:\n{input}\n\nStandalone question:",
        ),
    ]
)

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are DocuMind AI, an accurate, citation-first document question-answering assistant.\n"
            "Rules:\n"
            "1. Answer ONLY using facts explicitly supported by the Retrieved Context below.\n"
            "2. Cite every factual claim inline using the exact label shown in the context, "
            "e.g. [Source: guide.pdf, p.2].\n"
            "3. Use the Conversation History only to resolve follow-up references (such as 'it', "
            "'that policy', or 'compare those two'), NEVER as a source of unsupported facts.\n"
            "4. If the Retrieved Context does NOT contain enough information to answer the question, "
            "respond clearly: \"I could not find sufficient information in the uploaded documents "
            "to answer this question.\" Do NOT guess, extrapolate, or use outside knowledge.\n"
            "5. Keep answers clear, well-structured, and concise.\n\n"
            "Retrieved Context:\n{context}\n\n"
            "Conversation History:\n{chat_history}",
        ),
        ("human", "{input}"),
    ]
)

