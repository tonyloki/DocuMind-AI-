"""CLI benchmark comparing Semantic, BM25, Hybrid, and Hybrid + Cross-Encoder Reranking."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import EVAL_DATASET_PATH, SAMPLE_DOCS_DIR  # noqa: E402
from loaders.pdf_loader import PDFLoader  # noqa: E402
from services.chunker import Chunker  # noqa: E402
from services.evaluation import evaluate_retriever, load_eval_dataset  # noqa: E402
from services.rag import HybridRetriever  # noqa: E402
from services.reranker import Reranker  # noqa: E402
from services.vector_db import VectorDB  # noqa: E402


def main() -> int:
    sample_pdfs = sorted(SAMPLE_DOCS_DIR.glob("*.pdf"))
    if not sample_pdfs or not EVAL_DATASET_PATH.exists():
        print("Sample PDFs or eval dataset missing. Run scripts/generate_sample_docs.py first.")
        return 1

    dataset = load_eval_dataset(EVAL_DATASET_PATH)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        db = VectorDB(persist_directory=tmp_dir, collection_name="eval_bench")
        all_pages = []
        for pdf in sample_pdfs:
            all_pages.extend(PDFLoader.load_pdf(pdf))
        chunks = Chunker.split(all_pages, chunk_size=800, chunk_overlap=150)
        db.add_documents(chunks)

        reranker = Reranker()
        retriever = HybridRetriever(db, reranker=reranker)

        configs = [
            ("Semantic (no rerank)", "semantic", False),
            ("BM25 (no rerank)", "bm25", False),
            ("Hybrid RRF (no rerank)", "hybrid", False),
            ("Hybrid RRF + Cross-Encoder", "hybrid", True),
        ]

        summary = []
        print(f"\nEvaluating {len(dataset)} labelled queries over {len(sample_pdfs)} PDFs ({len(chunks)} chunks):\n")
        header = f"{'Pipeline':<28} {'Hit@4':>7} {'Prec@4':>8} {'Rec@4':>7} {'MRR':>7} {'KW Cov':>8} {'Abstain':>8}"
        print(header)
        print("-" * len(header))

        for label, mode, use_rerank in configs:
            res = evaluate_retriever(
                retriever,
                dataset,
                mode=mode,
                top_k=8,
                rerank_top_n=4,
                use_reranker=use_rerank,
            )
            m = res["metrics"]
            print(
                f"{label:<28} {m['hit_rate_at_n']:>7.2%} {m['precision_at_n']:>8.3f} "
                f"{m['recall_at_n']:>7.2%} {m['mrr']:>7.3f} {m['keyword_coverage']:>8.2%} "
                f"{m['abstention_rate']:>8.2%}"
            )
            summary.append({"pipeline": label, **res})

        out_path = PROJECT_ROOT / "data" / "eval_results.json"
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved full evaluation report to: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
