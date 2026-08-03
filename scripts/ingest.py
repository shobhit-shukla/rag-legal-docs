"""
One-shot ingestion: parse PDF → build ChromaDB index → save BM25.
Run this once before starting the API or GUI.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import settings
from src.ingestion.pdf_parser import LegalPDFParser
from src.retrieval.retriever import HybridRetriever

PDF = Path("data/raw/gdpr.pdf")
BM25 = Path("data/bm25.pkl")

use_local = settings.llm_provider == "local"
embed_model = settings.lmstudio_embed_model if use_local else "all-MiniLM-L6-v2"
lmstudio_url = settings.lmstudio_base_url if use_local else None

print(f"Parsing {PDF}...")
doc = LegalPDFParser().parse(PDF)
print(f"  {doc.total_pages} pages · {len(doc.raw_sections)} sections · {len(doc.chunks)} chunks")

print(f"\nBuilding index with embeddings: {embed_model}")
retriever = HybridRetriever.from_chunks(
    doc.chunks,
    persist_dir=settings.chroma_persist_dir,
    embedding_model=embed_model,
    lmstudio_url=lmstudio_url,
    top_k_dense=settings.top_k_dense,
    top_k_bm25=settings.top_k_bm25,
)
retriever.save_bm25(str(BM25))

print(f"\nDone. Index saved to {settings.chroma_persist_dir} and {BM25}")
print("Run the GUI:  .venv/bin/streamlit run app.py")
print("Run the API:  .venv/bin/uvicorn src.api.main:app --reload")
