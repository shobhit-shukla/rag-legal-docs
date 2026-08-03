"""
Agentic routing layer with 4 tools.

The agent decides which tool to call based on the question type:
  - search_articles   → hybrid RAG search across all loaded regulations
  - get_article       → fetch a specific article by number + regulation
  - compare_articles  → compare same topic across GDPR vs EU AI Act
  - summarise_chapter → summarise an entire chapter

Uses Groq / LM Studio function-calling to route.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from groq import Groq
from openai import OpenAI

from src.ingestion.pdf_parser import DocumentChunk
from src.generation.chain import _SYSTEM_PROMPT, _build_context, RAGAnswer, SourceRef


# ── Tool definitions (OpenAI function-calling format) ─────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_articles",
            "description": (
                "Search for relevant articles across all loaded regulations "
                "(GDPR, EU AI Act) using hybrid retrieval. Use for general questions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query"},
                    "regulation": {
                        "type": "string",
                        "enum": ["all", "gdpr", "eu_ai_act"],
                        "description": "Which regulation to search. Default: all",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_article",
            "description": "Fetch the full text of a specific article by number.",
            "parameters": {
                "type": "object",
                "properties": {
                    "article_number": {"type": "string", "description": "e.g. '17' or '83'"},
                    "regulation": {
                        "type": "string",
                        "enum": ["gdpr", "eu_ai_act"],
                        "description": "Which regulation the article belongs to",
                    },
                },
                "required": ["article_number", "regulation"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_articles",
            "description": (
                "Compare how GDPR and EU AI Act treat the same topic. "
                "Use when the question asks about differences between regulations."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "Topic to compare, e.g. 'data subject rights'"},
                },
                "required": ["topic"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarise_chapter",
            "description": "Summarise all articles within a specific chapter of a regulation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "chapter_number": {"type": "string", "description": "Roman or arabic numeral, e.g. 'III'"},
                    "regulation": {
                        "type": "string",
                        "enum": ["gdpr", "eu_ai_act"],
                    },
                },
                "required": ["chapter_number", "regulation"],
            },
        },
    },
]


# ── Agent ─────────────────────────────────────────────────────────────────────

class LegalAgent:
    """
    Agentic wrapper around the retriever.
    Routes questions to the right tool, then generates a grounded answer.
    """

    def __init__(
        self,
        retriever,
        chunk_lookup: dict[str, DocumentChunk],
        client,          # Groq or OpenAI client
        model: str,
        top_k: int = 5,
        reranker=None,
    ) -> None:
        self._retriever = retriever
        self._chunks = chunk_lookup
        self._client = client
        self._model = model
        self._top_k = top_k
        self._reranker = reranker

    def run(self, question: str) -> RAGAnswer:
        # Step 1: let LLM pick a tool
        tool_call = self._route(question)
        tool_name = tool_call["name"]
        args = tool_call["args"]

        # Step 2: execute tool → get chunks
        retrieved, tool_note = self._execute_tool(tool_name, args)

        # Step 3: optionally rerank
        if self._reranker and retrieved:
            retrieved = self._reranker.rerank(question, retrieved, self._chunks, top_k=self._top_k)

        # Step 4: generate answer
        passages, sources = _build_context(retrieved, self._chunks)
        prompt = (
            f"[Tool used: {tool_name}]\n{tool_note}\n\n"
            + "Context passages:\n\n"
            + "\n\n".join(passages)
            + f"\n\n---\nQuestion: {question}\n\nAnswer with article citations:"
        )

        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            max_tokens=1024,
            temperature=0.1,
        )
        answer = response.choices[0].message.content.strip()
        return RAGAnswer(answer=answer, sources=sources, question=question)

    # ── Tool router ───────────────────────────────────────────────────────────

    def _route(self, question: str) -> dict:
        """Ask the LLM which tool to use."""
        try:
            resp = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": "You are a legal routing assistant. Pick the best tool for the user's question."},
                    {"role": "user", "content": question},
                ],
                tools=TOOLS,
                tool_choice="auto",
            )
            msg = resp.choices[0].message
            if msg.tool_calls:
                tc = msg.tool_calls[0]
                return {"name": tc.function.name, "args": json.loads(tc.function.arguments)}
        except Exception:
            pass
        # fallback to search_articles
        return {"name": "search_articles", "args": {"query": question, "regulation": "all"}}

    # ── Tool implementations ──────────────────────────────────────────────────

    def _execute_tool(self, name: str, args: dict):
        if name == "search_articles":
            return self._tool_search(args.get("query", ""), args.get("regulation", "all"))
        elif name == "get_article":
            return self._tool_get_article(args.get("article_number", ""), args.get("regulation", "gdpr"))
        elif name == "compare_articles":
            return self._tool_compare(args.get("topic", ""))
        elif name == "summarise_chapter":
            return self._tool_summarise_chapter(args.get("chapter_number", ""), args.get("regulation", "gdpr"))
        return [], "Unknown tool"

    def _tool_search(self, query: str, regulation: str):
        results = self._retriever.query(query, top_k=self._top_k * 2)
        if regulation != "all":
            results = [
                r for r in results
                if self._chunks.get(r.chunk_id, DocumentChunk("", "", {})).metadata.get("source", "").find(regulation) != -1
            ]
        return results[: self._top_k], f"Searched '{query}' in {regulation}"

    def _tool_get_article(self, article_number: str, regulation: str):
        matches = [
            c for c in self._chunks.values()
            if c.metadata.get("article_number") == article_number
            and regulation in c.metadata.get("source", "")
        ]
        from src.retrieval.retriever import RetrievedChunk
        results = [
            RetrievedChunk(chunk_id=c.chunk_id, rrf_score=1.0, dense_score=1.0)
            for c in matches
        ]
        return results, f"Fetched Article {article_number} from {regulation}"

    def _tool_compare(self, topic: str):
        results = self._retriever.query(topic, top_k=self._top_k * 2)
        return results[: self._top_k], f"Comparing '{topic}' across regulations"

    def _tool_summarise_chapter(self, chapter_number: str, regulation: str):
        matches = [
            c for c in self._chunks.values()
            if c.metadata.get("section_type") in ("article", "chapter")
            and regulation in c.metadata.get("source", "")
        ]
        from src.retrieval.retriever import RetrievedChunk
        results = [
            RetrievedChunk(chunk_id=c.chunk_id, rrf_score=1.0, dense_score=1.0)
            for c in matches[:self._top_k]
        ]
        return results, f"Summarising Chapter {chapter_number} of {regulation}"
