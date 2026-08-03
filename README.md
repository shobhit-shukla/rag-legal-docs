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
                   │ HTTP
     ┌─────────────▼─────────────┐
     │      FastAPI Backend       │
     │      (src/api/main.py)     │
     └──┬────────────────────┬───┘
        │                    │
        ▼                    ▼
┌──────────────┐    ┌────────────────┐
│  Hybrid      │    │   Groq LLM     │
│  Retriever   │    │ llama-3.3-70b  │
│              │    └────────────────┘
│ ChromaDB /   │
│ pgvector     │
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

| Layer | Local (dev) | Production |
|---|---|---|
| **LLM** | Gemma 4 via LM Studio | Groq llama-3.3-70b |
| **Embeddings** | nomic-embed-text via LM Studio | sentence-transformers |
| **Vector DB** | ChromaDB (local) | pgvector on Neon |
| **Keyword search** | BM25Okapi | BM25Okapi |
| **Reranker** | cross-encoder/ms-marco-MiniLM-L-6-v2 | same |
| **Tracing** | Langfuse | Langfuse |
| **Backend** | FastAPI + Uvicorn | FastAPI on Koyeb |
| **Frontend** | Streamlit | Streamlit Cloud |

---

## Project Structure

```
rag-legal-docs/
├── app.py                          # Streamlit chat UI
├── Dockerfile                      # for Koyeb deployment
├── requirements.txt
├── .env.example                    # copy to .env and fill keys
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
├── scripts/
│   ├── ingest.py                   # build vector index
│   ├── evaluate.py                 # RAGAS evaluation pipeline
│   ├── download_gdpr.py            # GDPR PDF downloader
│   └── download_eu_ai_act.py       # EU AI Act PDF downloader
│
└── data/
    └── raw/                        # place PDFs here (gitignored)
```

---

## Quickstart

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
# GUI
streamlit run app.py

# API
uvicorn src.api.main:app --reload
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Liveness check |
| GET | `/stats` | Index stats (pages, chunks, model) |
| POST | `/query` | RAG answer with sources |
| POST | `/query/stream` | Streaming token response |
| POST | `/ingest` | Rebuild index from PDF |

### Example

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the right to erasure?"}'
```

```json
{
  "question": "What is the right to erasure?",
  "answer": "Under Article 17 of the GDPR, the data subject has the right to obtain erasure of personal data without undue delay...",
  "sources": [
    {
      "article_number": "17",
      "article_title": "Right to erasure ('right to be forgotten')",
      "page": 45,
      "rrf_score": 0.0321
    }
  ],
  "latency_ms": 1243.5
}
```

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Yes (cloud) | Groq API key |
| `LLM_PROVIDER` | Yes | `local` or `groq` |
| `DATABASE_URL` | Prod only | Neon Postgres connection string |
| `LMSTUDIO_BASE_URL` | Local only | LM Studio server URL |
| `LMSTUDIO_LLM_MODEL` | Local only | e.g. `gemma-4-e4b-it` |
| `LMSTUDIO_EMBED_MODEL` | Local only | e.g. `text-embedding-nomic-embed-text-v1.5` |
| `LANGFUSE_SECRET_KEY` | Optional | Langfuse tracing |
| `LANGFUSE_PUBLIC_KEY` | Optional | Langfuse tracing |

---

## Evaluation

```bash
python scripts/evaluate.py
```

Runs RAGAS evaluation on 5 ground-truth GDPR questions and outputs scores for:
- **Faithfulness** — is the answer grounded in retrieved context?
- **Answer relevancy** — does the answer address the question?
- **Context precision** — are retrieved chunks relevant?
- **Context recall** — are relevant chunks being retrieved?

---

## Deployment

| Service | Role | Cost |
|---|---|---|
| [Streamlit Cloud](https://share.streamlit.io) | Frontend | Free |
| [Koyeb](https://koyeb.com) | FastAPI backend | Free tier |
| [Neon](https://neon.tech) | pgvector database | Free tier |
| [Groq](https://console.groq.com) | LLM inference | Free tier |
| [Langfuse](https://cloud.langfuse.com) | Tracing | Free tier |

---

## Key Design Decisions

**Why not LlamaIndex/LangChain?** Built from scratch for full control over chunking and retrieval. Article-aware PDF parsing treats GDPR article boundaries as natural chunk boundaries — generic splitters miss this.

**Why hybrid retrieval?** BM25 catches exact article references ("Article 17"), dense search catches semantic queries ("right to be forgotten"). Neither alone is sufficient for legal text.

**Why cross-encoder reranking?** Bi-encoders encode query and document independently — lossy. Cross-encoders see both together and rerank the top-10 RRF results with higher accuracy before passing to the LLM.

**Why Groq?** 500-800 tokens/sec on custom LPU hardware — critical for a streaming chat UI where latency is visible to the user.
