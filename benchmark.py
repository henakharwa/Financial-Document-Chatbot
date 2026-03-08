"""Benchmark RAG vs PageIndex (vectorless) on the same document and questions.

Measures: latency (retrieval + generation), and optionally answer quality.
PageIndex is expected to outperform on large financial documents due to
reasoning-based retrieval over structure rather than semantic similarity.
"""
import argparse
import json
import sys
import time
from pathlib import Path

# Add project root
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR, RESULTS_DIR
from src.rag import RAGPipeline
from src.pageindex_rag import PageIndexRAG
from eval_questions import get_eval_questions


def run_benchmark(
    pdf_path: Path,
    questions: list,
    max_questions: int = 5,
    out_dir: Path = RESULTS_DIR,
) -> dict:
    """Run both pipelines on the same questions and collect metrics."""
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    questions = questions[:max_questions]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "document": str(pdf_path),
        "num_questions": len(questions),
        "rag": {"latencies": [], "answers": [], "retrieval_times": [], "generation_times": []},
        "pageindex": {"latencies": [], "answers": [], "retrieval_times": [], "generation_times": []},
    }

    # --- RAG ---
    print("Building RAG index (chunk + embed)...")
    t0 = time.perf_counter()
    rag = RAGPipeline()
    rag.index_pdf(pdf_path)
    rag_index_time = time.perf_counter() - t0
    print(f"  RAG index time: {rag_index_time:.1f}s")

    for i, q in enumerate(questions):
        print(f"  RAG Q{i+1}: {q[:60]}...")
        t0 = time.perf_counter()
        t_ret = time.perf_counter()
        chunks = rag.retrieve(q)
        retrieval_time = time.perf_counter() - t_ret
        answer = rag.query(q)
        total_time = time.perf_counter() - t0
        results["rag"]["retrieval_times"].append(retrieval_time)
        results["rag"]["generation_times"].append(total_time - retrieval_time)
        results["rag"]["latencies"].append(total_time)
        results["rag"]["answers"].append({"question": q, "answer": answer})

    # --- PageIndex-style ---
    print("Building PageIndex (tree + summaries)...")
    t0 = time.perf_counter()
    pi = PageIndexRAG()
    pi.index_pdf(pdf_path)
    pi_index_time = time.perf_counter() - t0
    print(f"  PageIndex build time: {pi_index_time:.1f}s")

    for i, q in enumerate(questions):
        print(f"  PageIndex Q{i+1}: {q[:60]}...")
        t0 = time.perf_counter()
        t_ret = time.perf_counter()
        _ = pi.retrieve(q)
        retrieval_time = time.perf_counter() - t_ret
        answer = pi.query(q)
        total_time = time.perf_counter() - t0
        results["pageindex"]["retrieval_times"].append(retrieval_time)
        results["pageindex"]["generation_times"].append(total_time - retrieval_time)
        results["pageindex"]["latencies"].append(total_time)
        results["pageindex"]["answers"].append({"question": q, "answer": answer})

    # Summary metrics
    def avg(lst):
        return sum(lst) / len(lst) if lst else 0

    results["summary"] = {
        "rag": {
            "avg_latency_sec": avg(results["rag"]["latencies"]),
            "avg_retrieval_sec": avg(results["rag"]["retrieval_times"]),
            "avg_generation_sec": avg(results["rag"]["generation_times"]),
            "index_time_sec": rag_index_time,
        },
        "pageindex": {
            "avg_latency_sec": avg(results["pageindex"]["latencies"]),
            "avg_retrieval_sec": avg(results["pageindex"]["retrieval_times"]),
            "avg_generation_sec": avg(results["pageindex"]["generation_times"]),
            "index_time_sec": pi_index_time,
        },
    }

    out_file = out_dir / "benchmark_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {out_file}")
    print("\n--- Summary ---")
    print("RAG       avg latency: {:.2f}s  (retrieval: {:.2f}s, gen: {:.2f}s)".format(
        results["summary"]["rag"]["avg_latency_sec"],
        results["summary"]["rag"]["avg_retrieval_sec"],
        results["summary"]["rag"]["avg_generation_sec"],
    ))
    print("PageIndex avg latency: {:.2f}s  (retrieval: {:.2f}s, gen: {:.2f}s)".format(
        results["summary"]["pageindex"]["avg_latency_sec"],
        results["summary"]["pageindex"]["avg_retrieval_sec"],
        results["summary"]["pageindex"]["avg_generation_sec"],
    ))
    return results


def main():
    parser = argparse.ArgumentParser(description="Benchmark RAG vs PageIndex on a financial PDF")
    parser.add_argument("--pdf", type=str, default=None, help="Path to PDF (default: data/fed_financial_stability_2024.pdf)")
    parser.add_argument("--max-questions", type=int, default=5, help="Max number of eval questions")
    parser.add_argument("--doc-type", choices=["generic", "fed"], default="fed", help="Question set")
    parser.add_argument("--out-dir", type=str, default=str(RESULTS_DIR), help="Output directory")
    args = parser.parse_args()
    pdf_path = Path(args.pdf) if args.pdf else DATA_DIR / "fed_financial_stability_2024.pdf"
    questions = get_eval_questions(args.doc_type)
    run_benchmark(pdf_path, questions, max_questions=args.max_questions, out_dir=Path(args.out_dir))


if __name__ == "__main__":
    main()
