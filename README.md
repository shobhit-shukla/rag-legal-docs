---
title: GDPR Legal RAG
emoji: ⚖️
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: "1.45.1"
app_file: app.py
pinned: true
---

# RAG Legal Docs

Production-grade Retrieval-Augmented Generation system for EU legal documents (GDPR + EU AI Act).

Answers legal questions with grounded citations using hybrid retrieval, cross-encoder reranking, and a streaming chat UI.

---

## Architecture

```
User Question
     │
     ▼
┌─────────────────────────────────────────────┐
│              Streamlit UI  (app.py)          │
└──────────────────┬──────────────────────────┘
                   │
     ┌─────────────▼─────────────┐
     │      RAG Chain             │
     │   (in-process on HF)       │
     └──┬────────────────────┬───┘
        │                    │
        ▼                    ▼
┌──────────────┐    ┌────────────────┐
│  Hybrid      │    │   Groq LLM     │
│  Retriever   │    │ llama-3.3-70b  │
│              │    └────────────────┘
│ ChromaDB     │
│    +         │
│ BM25Okapi    │
│    +         │
│ RRF Fusion   │
│    +         │
│ Cross-encoder│
│  Reranker    │
└──────────────┘
```

### Retrieval pipeline

```
Query → Dense search (embeddings)  ─┐
      → Sparse search (BM25)        ├→ RRF Fusion → Cross-encoder rerank → LLM
                                    ┘
```

---

## Stack

| Layer | Technology |
|---|---|
| **LLM** | Groq llama-3.3-70b-versatile |
| **Embeddings** | sentence-transformers all-MiniLM-L6-v2 |
| **Vector DB** | ChromaDB (persistent on HF) |
| **Keyword search** | BM25Okapi |
| **Reranker** | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| **Tracing** | Langfuse |
| **Frontend** | Streamlit |

---

## Project Structure

```
rag-legal-docs/
├── app.py                          # Streamlit chat UI
├── requirements.txt
├── .env.example
│
├── src/
│   ├── config.py                   # typed settings (pydantic)
│   ├── ingestion/
│   │   └── pdf_parser.py           # PyMuPDF parser → 642 chunks
│   ├── retrieval/
│   │   ├── retriever.py            # ChromaDB + BM25 + RRF
│   │   ├── pg_retriever.py         # pgvector + BM25 + RRF (prod)
│   │   └── reranker.py             # cross-encoder reranker
│   ├── generation/
│   │   ├── chain.py                # RAG chain (Groq + LM Studio)
│   │   └── agent.py                # agentic router (4 tools)
│   └── api/
│       └── main.py                 # FastAPI endpoints
│
└── scripts/
    ├── ingest.py                   # build vector index
    ├── evaluate.py                 # RAGAS evaluation pipeline
    ├── download_gdpr.py            # GDPR PDF downloader
    └── download_eu_ai_act.py       # EU AI Act PDF downloader
```

---

## Local Setup

### 1. Clone and install

```bash
git clone https://github.com/shobhit/rag-legal-docs.git
cd rag-legal-docs
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env — add your GROQ_API_KEY at minimum
```

### 3. Add the GDPR PDF

Download from [EUR-Lex](https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=CELEX:32016R0679) and save to `data/raw/gdpr.pdf`.

### 4. Build the index

```bash
python scripts/ingest.py
```

### 5. Run

```bash
streamlit run app.py
```

---

## API Endpoints (FastAPI)

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Liveness check |
| GET | `/stats` | Index stats |
| POST | `/query` | RAG answer with sources |
| POST | `/query/stream` | Streaming token response |
| POST | `/ingest` | Rebuild index from PDF |

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Yes | Groq API key |
| `LLM_PROVIDER` | Yes | `local` or `groq` |
| `DATABASE_URL` | Prod only | Neon Postgres connection string |
| `LANGFUSE_SECRET_KEY` | Optional | Langfuse tracing |
| `LANGFUSE_PUBLIC_KEY` | Optional | Langfuse tracing |

---

## Key Design Decisions

**Why not LlamaIndex/LangChain?** Built from scratch for full control over chunking and retrieval. Article-aware PDF parsing treats GDPR article boundaries as natural chunk boundaries.

**Why hybrid retrieval?** BM25 catches exact article references ("Article 17"), dense search catches semantic queries ("right to be forgotten"). Neither alone is sufficient for legal text.

**Why cross-encoder reranking?** Bi-encoders encode query and document independently — lossy. Cross-encoders see both together and rerank top-10 RRF results with higher accuracy.

**Why Groq?** 500-800 tokens/sec on custom LPU hardware — critical for a streaming chat UI where latency is visible to the user.
