"""
Prebuild the Chroma + BM25 index so the Space never builds it at startup.

Run ONCE locally, then commit data/chroma/ and data/bm25.pkl.
Cuts cold start from ~60s of CPU-heavy embedding down to model load only —
which is the main thing that burned your CPU Basic quota.

    python scripts/build_index.py

Re-run whenever the corpus or chunking strategy changes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import settings
from src.ingestion.pdf_parser import LegalPDFParser
from src.retrieval.retriever import HybridRetriever


PDF = Path("data/raw/gdpr.pdf")
PERSIST_DIR = "./data/chroma"
BM25_PATH = "./data/bm25.pkl"
STATS_PATH = Path("data/index_stats.json")


def main() -> None:
    if not PDF.exists():
        sys.exit(f"{PDF} not found — run scripts/download_corpus.py first.")

    print(f"Parsing {PDF}...")
    doc = LegalPDFParser().parse(PDF)
    chunks = doc.chunks
    print(f"  {doc.total_pages} pages, {len(chunks)} chunks")

    print("Building Chroma + BM25 index (this is the slow part)...")
    retriever = HybridRetriever.from_chunks(
        chunks,
        persist_dir=PERSIST_DIR,
        embedding_model="all-MiniLM-L6-v2",   # must match what app.py loads
        top_k_dense=settings.top_k_dense,
        top_k_bm25=settings.top_k_bm25,
    )
    retriever.save_bm25(BM25_PATH)

    # Sidebar metrics come from the parsed doc, which the Space no longer has.
    # Persist them so app.py can show real numbers without re-parsing the PDF.
    stats = {
        "pages": doc.total_pages,
        "articles": sum(1 for s in doc.raw_sections if s["type"] == "article"),
        "chunks": len(chunks),
    }
    STATS_PATH.write_text(json.dumps(stats, indent=2))

    print(f"\nDone. Committed artifacts:")
    print(f"  {PERSIST_DIR}/")
    print(f"  {BM25_PATH}")
    print(f"  {STATS_PATH}")
    print(f"\nStats: {stats}")


if __name__ == "__main__":
    main()
