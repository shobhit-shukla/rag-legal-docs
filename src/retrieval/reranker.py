"""
Cross-encoder reranker: scores every (query, chunk) pair jointly.
Runs after RRF fusion, before the LLM call.

Why: bi-encoders (embeddings) encode query and chunk separately → fast but lossy.
Cross-encoders see both together → much more accurate, but too slow for full corpus.
We use it only on the small RRF shortlist (e.g. top-10 → rerank → top-5).
"""

from __future__ import annotations

from sentence_transformers import CrossEncoder

from src.ingestion.pdf_parser import DocumentChunk
from src.retrieval.retriever import RetrievedChunk


_DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    """
    Drop-in post-processor for any retriever.

    Usage:
        reranker = CrossEncoderReranker()
        reranked = reranker.rerank(query, retrieved_chunks, chunk_lookup, top_k=5)
    """

    def __init__(self, model: str = _DEFAULT_MODEL) -> None:
        print(f"Loading cross-encoder: {model}")
        self._model = CrossEncoder(model)

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        chunk_lookup: dict[str, DocumentChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return candidates

        pairs = []
        valid = []
        for r in candidates:
            chunk = chunk_lookup.get(r.chunk_id)
            if chunk:
                pairs.append([query, chunk.text])
                valid.append(r)

        scores = self._model.predict(pairs)

        ranked = sorted(
            zip(valid, scores),
            key=lambda x: x[1],
            reverse=True,
        )[:top_k]

        # Return RetrievedChunks with cross-encoder score stored in rrf_score slot
        results = []
        for r, score in ranked:
            results.append(
                RetrievedChunk(
                    chunk_id=r.chunk_id,
                    rrf_score=float(score),   # overwrite with CE score for display
                    dense_score=r.dense_score,
                )
            )
        return results
