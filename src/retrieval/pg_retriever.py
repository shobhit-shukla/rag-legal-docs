"""
pgvector-based retriever for production deployment.
Stores chunks + embeddings in Neon Postgres.
Hybrid: pgvector dense search + BM25 sparse, fused with RRF.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import psycopg2
import psycopg2.extras

from src.ingestion.pdf_parser import DocumentChunk
from src.retrieval.retriever import RetrievedChunk, _rrf_fuse, _RRF_K


_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
_DIMS = 384


class PGRetriever:
    """
    Production retriever backed by Neon Postgres + pgvector.
    Drops ChromaDB entirely — one less moving part on the server.
    """

    def __init__(
        self,
        conn,
        bm25: BM25Okapi,
        ordered_ids: list[str],
        chunk_lookup: dict[str, DocumentChunk],
        embedder: SentenceTransformer,
        top_k_dense: int = 10,
        top_k_bm25: int = 10,
    ) -> None:
        self._conn = conn
        self._bm25 = bm25
        self._ordered_ids = ordered_ids
        self._chunks = chunk_lookup
        self._embedder = embedder
        self.top_k_dense = top_k_dense
        self.top_k_bm25 = top_k_bm25

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def from_chunks(
        cls,
        chunks: list[DocumentChunk],
        database_url: str,
        embedding_model: str = _EMBEDDING_MODEL,
        top_k_dense: int = 10,
        top_k_bm25: int = 10,
    ) -> "PGRetriever":
        embedder = SentenceTransformer(embedding_model)
        conn = psycopg2.connect(database_url)
        register_vector(conn)

        _init_schema(conn)

        chunk_lookup = {c.chunk_id: c for c in chunks}
        ordered_ids = list(chunk_lookup.keys())

        # Only ingest if table is empty
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM chunks")
            count = cur.fetchone()[0]

        if count == 0:
            print(f"Ingesting {len(chunks)} chunks into Postgres...")
            _ingest(conn, chunks, embedder)
            print("Postgres ingestion complete.")
        else:
            print(f"Postgres already has {count} chunks, skipping ingest.")

        # Build BM25 in memory from chunk texts
        tokenised = [c.text.lower().split() for c in chunks]
        bm25 = BM25Okapi(tokenised)

        return cls(conn, bm25, ordered_ids, chunk_lookup, embedder, top_k_dense, top_k_bm25)

    @classmethod
    def load(
        cls,
        database_url: str,
        embedding_model: str = _EMBEDDING_MODEL,
        top_k_dense: int = 10,
        top_k_bm25: int = 10,
    ) -> "PGRetriever":
        """
        Load retriever from existing Postgres table (no re-ingestion).
        Used at API startup when index is already built.
        """
        embedder = SentenceTransformer(embedding_model)
        conn = psycopg2.connect(database_url)
        register_vector(conn)

        # Load all chunks from DB to rebuild BM25 and chunk_lookup
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("SELECT id, text, metadata FROM chunks ORDER BY id")
            rows = cur.fetchall()

        chunks = [
            DocumentChunk(
                chunk_id=r["id"],
                text=r["text"],
                metadata=r["metadata"] if isinstance(r["metadata"], dict) else json.loads(r["metadata"]),
            )
            for r in rows
        ]

        chunk_lookup = {c.chunk_id: c for c in chunks}
        ordered_ids = list(chunk_lookup.keys())
        tokenised = [c.text.lower().split() for c in chunks]
        bm25 = BM25Okapi(tokenised)

        print(f"Loaded {len(chunks)} chunks from Postgres.")
        return cls(conn, bm25, ordered_ids, chunk_lookup, embedder, top_k_dense, top_k_bm25)

    # ── Query ─────────────────────────────────────────────────────────────────

    def query(self, question: str, top_k: int = 5) -> list[RetrievedChunk]:
        dense = self._dense_search(question)
        sparse = self._bm25_search(question)
        return _rrf_fuse(dense, sparse, top_k=top_k)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _dense_search(self, question: str) -> list[tuple[str, float]]:
        vec = self._embedder.encode(question).tolist()
        with self._conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, 1 - (embedding <=> %s::vector) AS score
                FROM chunks
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (vec, vec, self.top_k_dense),
            )
            rows = cur.fetchall()
        return [(r[0], float(r[1])) for r in rows]

    def _bm25_search(self, question: str) -> list[tuple[str, float]]:
        tokens = question.lower().split()
        scores = self._bm25.get_scores(tokens)
        top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        top_idx = top_idx[: self.top_k_bm25]
        return [
            (self._ordered_ids[i], float(scores[i]))
            for i in top_idx
            if i < len(self._ordered_ids)
        ]

    @property
    def chunk_lookup(self) -> dict[str, DocumentChunk]:
        return self._chunks


# ── Postgres helpers ──────────────────────────────────────────────────────────

def _init_schema(conn) -> None:
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS chunks (
                id      TEXT PRIMARY KEY,
                text    TEXT NOT NULL,
                embedding vector({_DIMS}),
                metadata JSONB
            )
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING ivfflat (embedding vector_cosine_ops)")
    conn.commit()


_BATCH = 64


def _ingest(conn, chunks: list[DocumentChunk], embedder: SentenceTransformer) -> None:
    for i in range(0, len(chunks), _BATCH):
        batch = chunks[i : i + _BATCH]
        texts = [c.text for c in batch]
        vecs = embedder.encode(texts, show_progress_bar=False)

        with conn.cursor() as cur:
            psycopg2.extras.execute_values(
                cur,
                "INSERT INTO chunks (id, text, embedding, metadata) VALUES %s ON CONFLICT (id) DO NOTHING",
                [
                    (c.chunk_id, c.text, vec.tolist(), json.dumps(_safe_meta(c.metadata)))
                    for c, vec in zip(batch, vecs)
                ],
            )
        conn.commit()
        print(f"  {min(i + _BATCH, len(chunks))}/{len(chunks)} chunks ingested")


def _safe_meta(meta: dict) -> dict:
    return {k: (v if v is not None else "") for k, v in meta.items()}
