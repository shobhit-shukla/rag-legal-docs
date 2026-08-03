"""
Hybrid retriever: ChromaDB dense search + BM25 sparse search,
fused with Reciprocal Rank Fusion (RRF).
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from chromadb import EmbeddingFunction, Documents, Embeddings
from rank_bm25 import BM25Okapi
from openai import OpenAI

from src.ingestion.pdf_parser import DocumentChunk


_RRF_K = 60  # standard RRF constant


class LMStudioEmbeddingFunction(EmbeddingFunction):
    """Calls LM Studio's local OpenAI-compatible embedding endpoint."""

    def __init__(
        self,
        model: str = "text-embedding-nomic-embed-text-v1.5",
        base_url: str = "http://localhost:1234/v1",
    ) -> None:
        self._model = model
        self._client = OpenAI(base_url=base_url, api_key="lm-studio")

    def __call__(self, input: Documents) -> Embeddings:
        response = self._client.embeddings.create(model=self._model, input=input)
        return [item.embedding for item in response.data]


class HybridRetriever:
    """
    Two-stage retriever:
      1. Dense (ChromaDB + sentence-transformers)
      2. Sparse (BM25Okapi over the same corpus)
      3. RRF fusion → top-k final results

    Usage:
        retriever = HybridRetriever.from_chunks(chunks)
        results = retriever.query("right to erasure", top_k=5)
    """

    def __init__(
        self,
        chroma_client: chromadb.ClientAPI,
        collection: chromadb.Collection,
        bm25: BM25Okapi,
        chunk_lookup: dict[str, DocumentChunk],  # chunk_id → chunk
        top_k_dense: int = 10,
        top_k_bm25: int = 10,
    ) -> None:
        self._client = chroma_client
        self._collection = collection
        self._bm25 = bm25
        self._chunk_lookup = chunk_lookup
        self._ordered_ids = list(chunk_lookup.keys())  # BM25 index order
        self.top_k_dense = top_k_dense
        self.top_k_bm25 = top_k_bm25

    @property
    def chunk_lookup(self) -> dict[str, DocumentChunk]:
        return self._chunk_lookup

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def from_chunks(
        cls,
        chunks: list[DocumentChunk],
        persist_dir: str = "./data/chroma",
        collection_name: str = "gdpr",
        embedding_model: str = "all-MiniLM-L6-v2",
        lmstudio_url: str | None = None,
        top_k_dense: int = 10,
        top_k_bm25: int = 10,
    ) -> "HybridRetriever":
        persist_dir = Path(persist_dir)
        persist_dir.mkdir(parents=True, exist_ok=True)

        if lmstudio_url:
            embed_fn = LMStudioEmbeddingFunction(
                model=embedding_model, base_url=lmstudio_url
            )
        else:
            embed_fn = SentenceTransformerEmbeddingFunction(model_name=embedding_model)

        client = chromadb.PersistentClient(path=str(persist_dir))

        collection = client.get_or_create_collection(
            name=collection_name,
            embedding_function=embed_fn,
            metadata={"hnsw:space": "cosine"},
        )

        chunk_lookup = {c.chunk_id: c for c in chunks}

        # Only ingest if collection is empty
        if collection.count() == 0:
            print(f"Ingesting {len(chunks)} chunks into ChromaDB...")
            _batch_upsert(collection, chunks)
            print("ChromaDB ingestion complete.")
        else:
            print(f"ChromaDB already has {collection.count()} chunks, skipping ingest.")

        # Build BM25 over tokenised chunk texts
        tokenised = [c.text.lower().split() for c in chunks]
        bm25 = BM25Okapi(tokenised)

        return cls(client, collection, bm25, chunk_lookup, top_k_dense, top_k_bm25)

    @classmethod
    def load(
        cls,
        persist_dir: str = "./data/chroma",
        collection_name: str = "gdpr",
        embedding_model: str = "all-MiniLM-L6-v2",
        bm25_path: str = "./data/bm25.pkl",
        top_k_dense: int = 10,
        top_k_bm25: int = 10,
    ) -> "HybridRetriever":
        """Load a pre-built index from disk (faster startup)."""
        embed_fn = SentenceTransformerEmbeddingFunction(model_name=embedding_model)
        client = chromadb.PersistentClient(path=persist_dir)
        collection = client.get_collection(
            name=collection_name, embedding_function=embed_fn
        )
        with open(bm25_path, "rb") as f:
            state = pickle.load(f)
        return cls(
            client,
            collection,
            state["bm25"],
            state["chunk_lookup"],
            top_k_dense,
            top_k_bm25,
        )

    def save_bm25(self, path: str = "./data/bm25.pkl") -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"bm25": self._bm25, "chunk_lookup": self._chunk_lookup}, f)

    # ── Query ─────────────────────────────────────────────────────────────────

    def query(self, question: str, top_k: int = 5) -> list[RetrievedChunk]:
        dense_ranked = self._dense_search(question)
        bm25_ranked = self._bm25_search(question)
        fused = _rrf_fuse(dense_ranked, bm25_ranked, top_k=top_k)
        return fused

    # ── Internal ──────────────────────────────────────────────────────────────

    def _dense_search(self, question: str) -> list[tuple[str, float]]:
        """Returns [(chunk_id, score)] sorted by cosine similarity descending."""
        results = self._collection.query(
            query_texts=[question],
            n_results=min(self.top_k_dense, self._collection.count()),
            include=["distances"],
        )
        ids = results["ids"][0]
        distances = results["distances"][0]
        # ChromaDB cosine distance → similarity: 1 - distance
        return [(cid, 1.0 - dist) for cid, dist in zip(ids, distances)]

    def _bm25_search(self, question: str) -> list[tuple[str, float]]:
        """Returns [(chunk_id, score)] sorted by BM25 score descending."""
        tokens = question.lower().split()
        scores = self._bm25.get_scores(tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        top_indices = top_indices[: self.top_k_bm25]
        results = []
        for idx in top_indices:
            if idx < len(self._ordered_ids):
                cid = self._ordered_ids[idx]
                results.append((cid, float(scores[idx])))
        return results


# ── RRF fusion ────────────────────────────────────────────────────────────────

def _rrf_fuse(
    dense: list[tuple[str, float]],
    sparse: list[tuple[str, float]],
    top_k: int,
) -> list["RetrievedChunk"]:
    scores: dict[str, float] = {}

    for rank, (cid, _) in enumerate(dense):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (_RRF_K + rank + 1)

    for rank, (cid, _) in enumerate(sparse):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (_RRF_K + rank + 1)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

    # Build dense-score lookup for display
    dense_map = {cid: s for cid, s in dense}

    return [
        RetrievedChunk(chunk_id=cid, rrf_score=rrf, dense_score=dense_map.get(cid, 0.0))
        for cid, rrf in ranked
    ]


# ── Result model ──────────────────────────────────────────────────────────────

class RetrievedChunk:
    __slots__ = ("chunk_id", "rrf_score", "dense_score")

    def __init__(self, chunk_id: str, rrf_score: float, dense_score: float) -> None:
        self.chunk_id = chunk_id
        self.rrf_score = rrf_score
        self.dense_score = dense_score

    def __repr__(self) -> str:
        return f"RetrievedChunk({self.chunk_id!r}, rrf={self.rrf_score:.4f})"


# ── ChromaDB batch helper ─────────────────────────────────────────────────────

_BATCH = 256


def _batch_upsert(collection: chromadb.Collection, chunks: list[DocumentChunk]) -> None:
    for i in range(0, len(chunks), _BATCH):
        batch = chunks[i : i + _BATCH]
        collection.upsert(
            ids=[c.chunk_id for c in batch],
            documents=[c.text for c in batch],
            metadatas=[_safe_meta(c.metadata) for c in batch],
        )


def _safe_meta(meta: dict) -> dict[str, Any]:
    """ChromaDB only accepts str/int/float/bool metadata values."""
    clean = {}
    for k, v in meta.items():
        if v is None:
            clean[k] = ""
        elif isinstance(v, (str, int, float, bool)):
            clean[k] = v
        else:
            clean[k] = str(v)
    return clean
