"""Interactive document chatbot: choose RAG or PageIndex (vectorless) backend."""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR
from src.rag import RAGPipeline
from src.pageindex_rag import PageIndexRAG


def main():
    parser = argparse.ArgumentParser(description="Financial document chatbot (RAG or PageIndex)")
    parser.add_argument("--pdf", type=str, default=None, help="Path to PDF (default: data/fed_financial_stability_2024.pdf)")
    parser.add_argument("--mode", choices=["rag", "pageindex"], default="pageindex", help="Retrieval mode: rag (vector) or pageindex (vectorless)")
    args = parser.parse_args()
    pdf_path = Path(args.pdf) if args.pdf else DATA_DIR / "fed_financial_stability_2024.pdf"
    if not pdf_path.is_file():
        print(f"PDF not found: {pdf_path}")
        print("Run: python scripts/download_docs.py  or place a PDF in data/")
        sys.exit(1)
    if args.mode == "rag":
        print("Loading RAG index (chunk + embed)...")
        backend = RAGPipeline()
        backend.index_pdf(pdf_path)
        print("RAG ready. Ask questions about the document.")
    else:
        print("Building PageIndex (tree + summaries)...")
        backend = PageIndexRAG()
        backend.index_pdf(pdf_path)
        print("PageIndex ready. Ask questions about the document.")
    print("Type your question and press Enter. Empty line or 'quit' to exit.\n")
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("quit", "exit", "q"):
            break
        if args.mode == "rag":
            answer = backend.query(q)
        else:
            answer = backend.query(q)
        print(f"\nAnswer: {answer}\n")
    print("Goodbye.")


if __name__ == "__main__":
    main()
