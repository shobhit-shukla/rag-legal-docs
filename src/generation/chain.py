"""
RAG generation chain — supports Groq (cloud) and LM Studio (local).
Includes: citation enforcement, cross-encoder reranking, Langfuse tracing.
"""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass

from groq import Groq
from openai import OpenAI

from src.ingestion.pdf_parser import DocumentChunk
from src.retrieval.retriever import RetrievedChunk


# ── Prompts ───────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """You are a precise EU legal assistant specialising in the \
General Data Protection Regulation (GDPR) and the EU AI Act.

Rules you MUST follow:
1. Answer using ONLY the provided context passages — never use prior knowledge.
2. Every factual claim MUST cite its source using the format: (Article N, GDPR) or (Article N, EU AI Act).
3. Cite ONLY the article number shown in the "Source:" line of the passage you drew the claim from.
   Passage body text often mentions OTHER article numbers as internal legal cross-references
   (e.g. "in accordance with Article 9(2)") — these are part of the law's own text, not citations
   for you to use. Never cite an article number just because it appears inside a passage's body.
4. If the context does not contain enough information, say: "The provided context does not cover this — please consult the full regulation."
5. Be concise and legally accurate. Do not paraphrase law loosely.
6. If multiple articles are relevant, cite all of them — each from its own passage's Source line."""

_CONTEXT_TEMPLATE = """Context passages:

{passages}

---
Question: {question}

Answer with article citations in the format (Article N, Regulation):"""


# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class RAGAnswer:
    answer: str
    sources: list["SourceRef"]
    question: str


@dataclass
class SourceRef:
    chunk_id: str
    article_number: str | None
    article_title: str | None
    page: int | None
    rrf_score: float
    preview: str


# ── Langfuse tracer (optional — no-ops if not configured) ─────────────────────

def _get_tracer():
    try:
        from langfuse import Langfuse
        from dotenv import dotenv_values
        from pathlib import Path

        # Read directly from .env so it works in-process without pydantic
        env = dotenv_values(Path(__file__).parent.parent.parent / ".env")
        key  = env.get("LANGFUSE_SECRET_KEY") or os.environ.get("LANGFUSE_SECRET_KEY", "")
        pk   = env.get("LANGFUSE_PUBLIC_KEY")  or os.environ.get("LANGFUSE_PUBLIC_KEY", "")
        host = (env.get("LANGFUSE_BASE_URL") or env.get("LANGFUSE_HOST")
                or os.environ.get("LANGFUSE_BASE_URL", "https://cloud.langfuse.com"))

        if key and pk:
            return Langfuse(secret_key=key, public_key=pk, host=host)
    except ImportError:
        pass
    return None


# ── Shared context builder ────────────────────────────────────────────────────

def _build_context(
    retrieved: list[RetrievedChunk],
    chunk_lookup: dict[str, DocumentChunk],
) -> tuple[list[str], list[SourceRef]]:
    passages: list[str] = []
    sources: list[SourceRef] = []
    for i, r in enumerate(retrieved, 1):
        chunk = chunk_lookup.get(r.chunk_id)
        if not chunk:
            continue
        art_num = chunk.metadata.get("article_number")
        source_tag = f"Article {art_num}, GDPR" if art_num else "GDPR (preamble)"
        passages.append(f"[Passage {i} — Source: {source_tag}]\n{chunk.text}")
        sources.append(SourceRef(
            chunk_id=r.chunk_id,
            article_number=chunk.metadata.get("article_number"),
            article_title=chunk.metadata.get("article_title") or "",
            page=chunk.metadata.get("page_start"),
            rrf_score=r.rrf_score,
            preview=chunk.text[:200],
        ))
    return passages, sources


# ── Groq chain ────────────────────────────────────────────────────────────────

class RAGChain:
    """Cloud RAG chain using Groq + optional cross-encoder reranker."""

    def __init__(
        self,
        retriever,
        chunk_lookup: dict[str, DocumentChunk],
        groq_api_key: str,
        model: str = "llama-3.3-70b-versatile",
        max_tokens: int = 1024,
        temperature: float = 0.1,
        top_k: int = 5,
        reranker=None,
    ) -> None:
        self._retriever = retriever
        self._chunks = chunk_lookup
        self._client = Groq(api_key=groq_api_key)
        self._model = model
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._top_k = top_k
        self._reranker = reranker
        self._tracer = _get_tracer()

    def _retrieve(self, question: str) -> list[RetrievedChunk]:
        # Fetch more candidates if reranker is active
        k = self._top_k * 2 if self._reranker else self._top_k
        candidates = self._retriever.query(question, top_k=k)
        if self._reranker:
            candidates = self._reranker.rerank(question, candidates, self._chunks, top_k=self._top_k)
        return candidates

    def run(self, question: str) -> RAGAnswer:
        trace_id = str(uuid.uuid4())
        retrieved = self._retrieve(question)
        passages, sources = _build_context(retrieved, self._chunks)
        context = _CONTEXT_TEMPLATE.format(
            passages="\n\n".join(passages), question=question
        )

        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": context},
            ],
            max_tokens=self._max_tokens,
            temperature=self._temperature,
        )
        answer = response.choices[0].message.content.strip()
        self._trace(trace_id, question, answer, sources)
        return RAGAnswer(answer=answer, sources=sources, question=question)

    def stream(self, question: str):
        trace_id = str(uuid.uuid4())
        retrieved = self._retrieve(question)
        passages, sources = _build_context(retrieved, self._chunks)
        context = _CONTEXT_TEMPLATE.format(
            passages="\n\n".join(passages), question=question
        )

        stream = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": context},
            ],
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            stream=True,
        )
        full_text = ""
        for event in stream:
            token = event.choices[0].delta.content or ""
            full_text += token
            yield token, None
        self._trace(trace_id, question, full_text, sources)
        yield None, RAGAnswer(answer=full_text, sources=sources, question=question)

    def _trace(self, trace_id, question, answer, sources):
        if not self._tracer:
            return
        try:
            self._tracer.trace(
                id=trace_id,
                name="rag_query",
                input=question,
                output=answer,
                metadata={
                    "model": self._model,
                    "sources": [s.chunk_id for s in sources],
                    "articles": [s.article_number for s in sources],
                },
            )
        except Exception:
            pass


# ── Local LM Studio chain ─────────────────────────────────────────────────────

class LocalRAGChain:
    """Local RAG chain using LM Studio (Gemma 4 or any loaded model)."""

    def __init__(
        self,
        retriever,
        chunk_lookup: dict[str, DocumentChunk],
        model: str = "gemma-4-e4b-it",
        base_url: str = "http://localhost:1234/v1",
        max_tokens: int = 1024,
        temperature: float = 0.1,
        top_k: int = 5,
        reranker=None,
    ) -> None:
        self._retriever = retriever
        self._chunks = chunk_lookup
        self._client = OpenAI(base_url=base_url, api_key="lm-studio")
        self._model = model
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._top_k = top_k
        self._reranker = reranker
        self._tracer = _get_tracer()

    def _retrieve(self, question: str) -> list[RetrievedChunk]:
        k = self._top_k * 2 if self._reranker else self._top_k
        candidates = self._retriever.query(question, top_k=k)
        if self._reranker:
            candidates = self._reranker.rerank(question, candidates, self._chunks, top_k=self._top_k)
        return candidates

    def run(self, question: str) -> RAGAnswer:
        retrieved = self._retrieve(question)
        passages, sources = _build_context(retrieved, self._chunks)
        context = _CONTEXT_TEMPLATE.format(
            passages="\n\n".join(passages), question=question
        )
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": context},
            ],
            max_tokens=self._max_tokens,
            temperature=self._temperature,
        )
        answer = response.choices[0].message.content.strip()
        self._trace(question, answer, sources)
        return RAGAnswer(answer=answer, sources=sources, question=question)

    def stream(self, question: str):
        retrieved = self._retrieve(question)
        passages, sources = _build_context(retrieved, self._chunks)
        context = _CONTEXT_TEMPLATE.format(
            passages="\n\n".join(passages), question=question
        )
        stream = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": context},
            ],
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            stream=True,
        )
        full_text = ""
        for event in stream:
            token = event.choices[0].delta.content or ""
            full_text += token
            yield token, None
        self._trace(question, full_text, sources)
        yield None, RAGAnswer(answer=full_text, sources=sources, question=question)

    def _trace(self, question, answer, sources):
        if not self._tracer:
            return
        try:
            self._tracer.trace(
                name="rag_query_local",
                input=question,
                output=answer,
                metadata={"model": self._model, "articles": [s.article_number for s in sources]},
            )
        except Exception:
            pass
