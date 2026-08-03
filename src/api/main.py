"""
FastAPI backend for the GDPR RAG system.

Endpoints:
  GET  /health          → liveness check
  GET  /stats           → index stats
  POST /query           → RAG answer (JSON)
  POST /query/stream    → RAG answer (SSE token stream)
  POST /ingest          → (re)build the index from PDF
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.config import settings
from src.generation.chain import RAGAnswer, RAGChain, LocalRAGChain, SourceRef
from src.ingestion.pdf_parser import LegalPDFParser


# ── State ─────────────────────────────────────────────────────────────────────

_chain = None
_doc_stats: dict = {}

PDF_PATH = Path("data/raw/gdpr.pdf")
BM25_PATH = Path("data/bm25.pkl")


def _build_index():
    print("Parsing PDF...")
    doc = LegalPDFParser().parse(PDF_PATH)
    chunks = doc.chunks
    chunk_lookup = {c.chunk_id: c for c in chunks}

    if settings.use_postgres:
        # ── Production: Neon pgvector ─────────────────────────────────────────
        print("Using Neon pgvector...")
        from src.retrieval.pg_retriever import PGRetriever
        retriever = PGRetriever.from_chunks(
            chunks,
            database_url=settings.database_url,
            top_k_dense=settings.top_k_dense,
            top_k_bm25=settings.top_k_bm25,
        )
    elif settings.llm_provider == "local":
        # ── Local dev: ChromaDB + LM Studio embeddings ────────────────────────
        print("Using ChromaDB + LM Studio embeddings...")
        from src.retrieval.retriever import HybridRetriever
        retriever = HybridRetriever.from_chunks(
            chunks,
            persist_dir=settings.chroma_persist_dir,
            embedding_model=settings.lmstudio_embed_model,
            lmstudio_url=settings.lmstudio_base_url,
            top_k_dense=settings.top_k_dense,
            top_k_bm25=settings.top_k_bm25,
        )
    else:
        # ── Groq only: ChromaDB + sentence-transformers ───────────────────────
        print("Using ChromaDB + sentence-transformers...")
        from src.retrieval.retriever import HybridRetriever
        retriever = HybridRetriever.from_chunks(
            chunks,
            persist_dir=settings.chroma_persist_dir,
            embedding_model="all-MiniLM-L6-v2",
            top_k_dense=settings.top_k_dense,
            top_k_bm25=settings.top_k_bm25,
        )

    # ── Pick LLM ──────────────────────────────────────────────────────────────
    if settings.llm_provider == "local" and not settings.use_postgres:
        chain = LocalRAGChain(
            retriever=retriever,
            chunk_lookup=chunk_lookup,
            model=settings.lmstudio_llm_model,
            base_url=settings.lmstudio_base_url,
            top_k=settings.top_k_final,
        )
    else:
        chain = RAGChain(
            retriever=retriever,
            chunk_lookup=chunk_lookup,
            groq_api_key=settings.groq_api_key,
            model=settings.groq_model,
            max_tokens=settings.groq_max_tokens,
            temperature=settings.groq_temperature,
            top_k=settings.top_k_final,
        )

    global _doc_stats
    _doc_stats = {
        "title": doc.title,
        "pages": doc.total_pages,
        "sections": len(doc.raw_sections),
        "chunks": len(chunks),
        "vector_db": "pgvector" if settings.use_postgres else "chromadb",
        "llm": settings.lmstudio_llm_model if settings.llm_provider == "local" else settings.groq_model,
    }

    return chain


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    global _chain
    _chain = _build_index()
    yield


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="GDPR Legal RAG API",
    description="Hybrid BM25 + dense retrieval over GDPR, answered by Groq LLM.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Models ────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=5, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)


class SourceRefOut(BaseModel):
    chunk_id: str
    article_number: str | None
    article_title: str | None
    page: int | None
    rrf_score: float
    preview: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceRefOut]
    latency_ms: float


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "index_ready": _chain is not None}


@app.get("/stats")
def stats():
    return _doc_stats


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if _chain is None:
        raise HTTPException(503, "Index not ready")
    t0 = time.perf_counter()
    result: RAGAnswer = _chain.run(req.question)
    latency_ms = (time.perf_counter() - t0) * 1000
    return QueryResponse(
        question=result.question,
        answer=result.answer,
        sources=[_to_out(s) for s in result.sources],
        latency_ms=round(latency_ms, 1),
    )


@app.post("/query/stream")
def query_stream(req: QueryRequest):
    if _chain is None:
        raise HTTPException(503, "Index not ready")

    def _gen():
        for token, _ in _chain.stream(req.question):
            if token:
                yield token

    return StreamingResponse(_gen(), media_type="text/plain")


@app.post("/ingest")
def ingest():
    global _chain
    import shutil
    if Path(settings.chroma_persist_dir).exists():
        shutil.rmtree(settings.chroma_persist_dir)
    _chain = _build_index()
    return {"status": "ok", **_doc_stats}


def _to_out(s: SourceRef) -> SourceRefOut:
    return SourceRefOut(
        chunk_id=s.chunk_id,
        article_number=s.article_number,
        article_title=s.article_title,
        page=s.page,
        rrf_score=round(s.rrf_score, 4),
        preview=s.preview,
    )
