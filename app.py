"""
Streamlit UI for the GDPR RAG system.

Three modes:
  - HF Spaces / no FASTAPI_URL → runs chain in-process (Groq + sentence-transformers)
  - FASTAPI_URL set             → calls deployed FastAPI backend
  - Local + LM_PROVIDER=local  → uses LM Studio (Gemma 4 + nomic embeddings)

Run locally:  streamlit run app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

st.set_page_config(
    page_title="GDPR Legal Assistant",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"📄 {len(sources)} source(s) used", expanded=False):
        for s in sources:
            art = s.get("article_number") or "—"
            title = s.get("article_title") or ""
            page = s.get("page") or "?"
            score = s.get("rrf_score", 0)
            preview = s.get("preview", "")
            st.markdown(
                f"**Article {art}**" + (f" — {title}" if title else "") + "  \n"
                f"Page {page} · RRF score `{score:.4f}`"
            )
            st.caption(preview[:300] + ("…" if len(preview) > 300 else ""))
            st.divider()


# ── Backend: HTTP (Koyeb) or in-process (local) ───────────────────────────────

def _get_fastapi_url() -> str | None:
    """Returns Koyeb FastAPI URL if configured, else None (use in-process)."""
    try:
        return st.secrets["FASTAPI_URL"]
    except Exception:
        import os
        return os.environ.get("FASTAPI_URL")


FASTAPI_URL = _get_fastapi_url()


def _query_via_http(question: str, top_k: int) -> tuple[str, list[dict]]:
    """Call deployed FastAPI on Koyeb."""
    resp = requests.post(
        f"{FASTAPI_URL}/query",
        json={"question": question, "top_k": top_k},
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["answer"], data["sources"]


def _stream_via_http(question: str, top_k: int):
    """Stream tokens from Koyeb FastAPI /query/stream endpoint."""
    with requests.post(
        f"{FASTAPI_URL}/query/stream",
        json={"question": question, "top_k": top_k},
        stream=True,
        timeout=60,
    ) as resp:
        resp.raise_for_status()
        for chunk in resp.iter_content(chunk_size=None, decode_unicode=True):
            if chunk:
                yield chunk


def _get_secret(key: str, default: str = "") -> str:
    """Read from Streamlit secrets (HF Spaces) or environment/.env."""
    try:
        return st.secrets[key]
    except Exception:
        import os
        from dotenv import dotenv_values
        env = dotenv_values(Path(__file__).parent / ".env")
        return env.get(key) or os.environ.get(key, default)


@st.cache_resource(show_spinner="Loading index and models…")
def _load_prebuilt_chain():
    """Loads the committed index — no PDF parsing, no re-embedding at cold start."""
    from src.config import settings
    from src.retrieval.retriever import HybridRetriever
    from src.retrieval.reranker import CrossEncoderReranker
    from src.generation.chain import RAGChain, LocalRAGChain

    use_local = settings.llm_provider == "local"

    retriever = HybridRetriever.load(
        persist_dir=settings.chroma_persist_dir,
        collection_name="gdpr",
        embedding_model="all-MiniLM-L6-v2",
        bm25_path="./data/bm25.pkl",
        top_k_dense=settings.top_k_dense,
        top_k_bm25=settings.top_k_bm25,
    )
    chunk_lookup = retriever.chunk_lookup
    reranker = CrossEncoderReranker()

    if use_local:
        chain = LocalRAGChain(
            retriever=retriever, chunk_lookup=chunk_lookup,
            model=settings.lmstudio_llm_model, base_url=settings.lmstudio_base_url,
            top_k=settings.top_k_final, reranker=reranker,
        )
    else:
        groq_key = _get_secret("GROQ_API_KEY") or settings.groq_api_key
        chain = RAGChain(
            retriever=retriever, chunk_lookup=chunk_lookup,
            groq_api_key=groq_key, model=settings.groq_model,
            max_tokens=settings.groq_max_tokens, temperature=settings.groq_temperature,
            top_k=settings.top_k_final, reranker=reranker,
        )

    stats = json.loads(Path("data/index_stats.json").read_text())
    return chain, stats


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚖️ GDPR RAG")
    if FASTAPI_URL:
        st.caption(f"Backend: Koyeb")
        try:
            stats = requests.get(f"{FASTAPI_URL}/stats", timeout=5).json()
            st.metric("Pages", stats.get("pages", "—"))
            st.metric("Articles", "99")
            st.metric("Chunks", stats.get("chunks", "—"))
            st.caption(f"LLM: {stats.get('llm', '—')}")
            st.caption(f"DB: {stats.get('vector_db', '—')}")
        except Exception:
            st.warning("Backend unreachable")
    else:
        st.caption("Backend: in-process")
        chain, stats = _load_prebuilt_chain()
        st.metric("Pages", stats["pages"])
        st.metric("Articles", stats["articles"])
        st.metric("Chunks", stats["chunks"])

    st.divider()
    st.subheader("Settings")
    top_k = st.slider("Sources to retrieve", 1, 10, 5)
    stream_mode = st.toggle("Stream answer", value=True)

    st.divider()
    st.subheader("Quick questions")
    for q in [
        "What is the right to erasure?",
        "What are the lawful bases for processing?",
        "What must a privacy notice contain?",
        "When must a DPO be appointed?",
        "What are the rules for data transfers outside the EU?",
        "What fines can be imposed for GDPR violations?",
    ]:
        if st.button(q, use_container_width=True):
            st.session_state.pending_question = q

    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ── Chat ──────────────────────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("⚖️ GDPR Legal Assistant")

if not st.session_state.messages:
    st.markdown(
        "Ask a question about the **EU General Data Protection Regulation** "
        "and get an answer grounded in the actual legal text — every claim is "
        "cited to a specific article, and you can inspect the source passages "
        "behind each answer."
    )
    with st.expander("ℹ️ How this works — read before your first question", expanded=True):
        st.markdown(
            """
**How to use it**
1. Type a question in the box below, or click one of the sidebar's quick questions.
2. The answer streams in with inline citations like `(Article 17, GDPR)`.
3. Click **"📄 N source(s) used"** under any answer to see the exact passages
   retrieved, their page number, and a relevance score.

**What it's good at**
- Direct lookups — *"What does Article 17 say?"*
- Paraphrased/semantic questions — *"Can someone ask a company to delete their data?"*
- Multi-article synthesis — *"When must a Data Protection Officer be appointed?"*

**What it will (correctly) refuse**
- Questions outside the GDPR text — *"What's the capital of France?"*
- Articles that don't exist — *"What does Article 200 say?"* (GDPR has 99 articles)

In both refusal cases it will say the context doesn't cover it rather than
guessing — that's citation enforcement working as intended, not a bug.

**Under the hood:** hybrid retrieval (BM25 + dense embeddings) → cross-encoder
reranking → Groq `llama-3.3-70b` generates the answer from only the retrieved
passages. [See the full architecture on GitHub](https://github.com/shobhit-shukla/rag-legal-docs).
"""
        )

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            _render_sources(msg["sources"])

pending = st.session_state.pop("pending_question", None)
question = st.chat_input("Ask a GDPR question…") or pending

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        sources: list[dict] = []
        full_text = ""

        if FASTAPI_URL:
            # ── Remote backend (Koyeb) ────────────────────────────────────────
            if stream_mode:
                placeholder = st.empty()
                for token in _stream_via_http(question, top_k):
                    full_text += token
                    placeholder.markdown(full_text + "▌")
                placeholder.markdown(full_text)
                # fetch sources separately (stream endpoint doesn't return them)
                try:
                    _, sources = _query_via_http(question, top_k)
                except Exception:
                    pass
            else:
                with st.spinner("Thinking…"):
                    full_text, sources = _query_via_http(question, top_k)
                st.markdown(full_text)
        else:
            # ── Local in-process ──────────────────────────────────────────────
            if stream_mode:
                placeholder = st.empty()
                for token, final in chain.stream(question):
                    if token:
                        full_text += token
                        placeholder.markdown(full_text + "▌")
                    if final:
                        sources = [
                            {
                                "article_number": s.article_number,
                                "article_title": s.article_title,
                                "page": s.page,
                                "rrf_score": s.rrf_score,
                                "preview": s.preview,
                            }
                            for s in final.sources
                        ]
                placeholder.markdown(full_text)
            else:
                with st.spinner("Thinking…"):
                    result = chain.run(question)
                full_text = result.answer
                sources = [
                    {
                        "article_number": s.article_number,
                        "article_title": s.article_title,
                        "page": s.page,
                        "rrf_score": s.rrf_score,
                        "preview": s.preview,
                    }
                    for s in result.sources
                ]
                st.markdown(full_text)

        _render_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": full_text, "sources": sources}
    )
