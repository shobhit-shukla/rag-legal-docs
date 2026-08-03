"""
RAGAS evaluation pipeline.
Measures: faithfulness, answer_relevancy, context_precision, context_recall.

Run:
    .venv/bin/python scripts/evaluate.py

Outputs a JSON report to data/ragas_report.json
"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)

from src.config import settings
from src.ingestion.pdf_parser import LegalPDFParser
from src.retrieval.retriever import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.generation.chain import RAGChain, LocalRAGChain


# ── Ground-truth test set ─────────────────────────────────────────────────────

TEST_SET = [
    {
        "question": "What is the right to erasure under GDPR?",
        "ground_truth": (
            "Under Article 17 of the GDPR, the data subject has the right to obtain "
            "from the controller the erasure of personal data without undue delay where "
            "the data is no longer necessary, consent is withdrawn, or the data has been "
            "unlawfully processed."
        ),
    },
    {
        "question": "What are the lawful bases for processing personal data?",
        "ground_truth": (
            "Article 6 of the GDPR lists six lawful bases: consent, contract performance, "
            "legal obligation, vital interests, public task, and legitimate interests."
        ),
    },
    {
        "question": "When must a Data Protection Officer be appointed?",
        "ground_truth": (
            "Under Article 37, a DPO must be appointed when processing is carried out by "
            "a public authority, when core activities require large-scale systematic monitoring "
            "of data subjects, or when core activities involve large-scale processing of "
            "special categories of data."
        ),
    },
    {
        "question": "What fines can be imposed for GDPR violations?",
        "ground_truth": (
            "Article 83 of the GDPR provides for two tiers of fines: up to €10 million or "
            "2% of global annual turnover for less severe infringements, and up to €20 million "
            "or 4% of global annual turnover for more severe infringements."
        ),
    },
    {
        "question": "What are the conditions for valid consent under GDPR?",
        "ground_truth": (
            "Under Article 7, consent must be freely given, specific, informed, and unambiguous. "
            "The controller must demonstrate that consent was given. Consent can be withdrawn "
            "at any time and withdrawal must be as easy as giving consent."
        ),
    },
]


def main():
    print("Loading index...")
    doc = LegalPDFParser().parse("data/raw/gdpr.pdf")
    chunks = doc.chunks
    use_local = settings.llm_provider == "local"

    retriever = HybridRetriever.from_chunks(
        chunks,
        persist_dir=settings.chroma_persist_dir,
        embedding_model=settings.lmstudio_embed_model if use_local else "all-MiniLM-L6-v2",
        lmstudio_url=settings.lmstudio_base_url if use_local else None,
    )
    reranker = CrossEncoderReranker()
    chunk_lookup = {c.chunk_id: c for c in chunks}

    if use_local:
        chain = LocalRAGChain(
            retriever=retriever, chunk_lookup=chunk_lookup,
            model=settings.lmstudio_llm_model, base_url=settings.lmstudio_base_url,
            top_k=10, reranker=reranker,
        )
    else:
        chain = RAGChain(
            retriever=retriever, chunk_lookup=chunk_lookup,
            groq_api_key=settings.groq_api_key, model=settings.groq_model,
            top_k=10, reranker=reranker,
        )

    # ── Run pipeline on test set ──────────────────────────────────────────────
    print(f"\nRunning {len(TEST_SET)} test questions...")
    questions, answers, contexts, ground_truths = [], [], [], []

    for item in TEST_SET:
        q = item["question"]
        print(f"  Q: {q[:60]}...")
        result = chain.run(q)
        questions.append(q)
        answers.append(result.answer)
        contexts.append([s.preview for s in result.sources])
        ground_truths.append(item["ground_truth"])

    # ── RAGAS evaluation ──────────────────────────────────────────────────────
    print("\nRunning RAGAS evaluation...")
    dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    })

    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )

    report = {
        "faithfulness":      round(float(result["faithfulness"]), 4),
        "answer_relevancy":  round(float(result["answer_relevancy"]), 4),
        "context_precision": round(float(result["context_precision"]), 4),
        "context_recall":    round(float(result["context_recall"]), 4),
    }

    output = Path("data/ragas_report.json")
    output.write_text(json.dumps(report, indent=2))

    print(f"\n{'='*40}")
    print("RAGAS Results")
    print(f"{'='*40}")
    for k, v in report.items():
        bar = "█" * int(v * 20)
        print(f"  {k:<22} {v:.4f}  {bar}")
    print(f"\nSaved to {output}")


if __name__ == "__main__":
    main()
