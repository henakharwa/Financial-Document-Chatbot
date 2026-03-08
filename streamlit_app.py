"""Streamlit UI for financial document chat (RAG vs PageIndex).

- Upload or select a financial PDF.
- Choose backend: classic RAG, PageIndex (vectorless), or compare both.
- For each question, show answer + latency metrics (retrieval, generation, total).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR  # type: ignore
from src.llm import call_gemini  # type: ignore
from src.rag import RAGPipeline  # type: ignore
from src.pageindex_rag import PageIndexRAG  # type: ignore


def _ensure_sample_pdf() -> Path | None:
    """Return path to sample PDF if it exists, else None."""
    sample = DATA_DIR / "fed_financial_stability_2024.pdf"
    return sample if sample.is_file() else None


def _save_uploaded_file(uploaded) -> Path:
    DATA_DIR.mkdir(exist_ok=True)
    out_path = DATA_DIR / uploaded.name
    with open(out_path, "wb") as f:
        f.write(uploaded.getbuffer())
    return out_path


def _build_rag(pdf_path: Path) -> RAGPipeline:
    rag = RAGPipeline()
    rag.index_pdf(pdf_path)
    return rag


def _build_pageindex(pdf_path: Path) -> PageIndexRAG:
    pi = PageIndexRAG()
    pi.index_pdf(pdf_path)
    return pi


def _answer_with_metrics_rag(
    rag: RAGPipeline, question: str
) -> Tuple[str, Dict[str, float]]:
    """Answer using RAG and return (answer, metrics)."""
    t0 = time.perf_counter()
    t_ret0 = time.perf_counter()
    chunks = rag.retrieve(question)
    retrieval_time = time.perf_counter() - t_ret0

    context = "\n\n---\n\n".join(chunks)
    prompt = (
        "Answer the question based only on the following context "
        "from a financial document.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Provide a clear, concise answer. "
        "If the context does not contain enough information, say so."
    )
    t_gen0 = time.perf_counter()
    answer = call_gemini(prompt)
    generation_time = time.perf_counter() - t_gen0
    total_time = time.perf_counter() - t0

    return answer, {
        "retrieval": retrieval_time,
        "generation": generation_time,
        "total": total_time,
    }


def _answer_with_metrics_pageindex(
    pi: PageIndexRAG, question: str
) -> Tuple[str, Dict[str, float]]:
    """Answer using PageIndex-style RAG and return (answer, metrics)."""
    t0 = time.perf_counter()
    t_ret0 = time.perf_counter()
    context_chunks = pi.retrieve(question)
    retrieval_time = time.perf_counter() - t_ret0

    if not context_chunks:
        return (
            "I could not find relevant sections in the document for this question.",
            {"retrieval": retrieval_time, "generation": 0.0, "total": retrieval_time},
        )

    context = "\n\n---\n\n".join(context_chunks)
    prompt = (
        "Answer the question based only on the following context "
        "from a financial document.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Provide a clear, concise answer based only on the context."
    )
    t_gen0 = time.perf_counter()
    answer = call_gemini(prompt)
    generation_time = time.perf_counter() - t_gen0
    total_time = time.perf_counter() - t0

    return answer, {
        "retrieval": retrieval_time,
        "generation": generation_time,
        "total": total_time,
    }


def main() -> None:
    st.set_page_config(
        page_title="Financial Document Chat - RAG vs PageIndex",
        layout="wide",
    )
    st.title("📑 Financial Document Chat – RAG vs PageIndex")
    st.write(
        "Upload a large financial document (e.g. 10‑K, annual report, or Fed "
        "Financial Stability Report), then ask questions.\n\n"
        "**RAG** uses embeddings + similarity search; "
        "**PageIndex** uses a vectorless, reasoning-based tree over sections."
    )

    # Sidebar controls
    st.sidebar.header("Configuration")
    mode = st.sidebar.radio(
        "Backend",
        options=["RAG only", "PageIndex only", "Compare (both)"],
        index=2,
    )

    uploaded_file = st.sidebar.file_uploader(
        "Upload PDF (optional)",
        type=["pdf"],
    )

    sample_pdf = _ensure_sample_pdf()
    use_sample = st.sidebar.checkbox(
        "Use sample Fed Financial Stability Report",
        value=bool(sample_pdf and not uploaded_file),
        disabled=uploaded_file is not None or sample_pdf is None,
    )

    if uploaded_file is not None:
        pdf_path = _save_uploaded_file(uploaded_file)
        st.sidebar.success(f"Using uploaded file: {pdf_path.name}")
    elif use_sample and sample_pdf is not None:
        pdf_path = sample_pdf
        st.sidebar.info(f"Using sample PDF: {pdf_path.name}")
    else:
        pdf_path = None
        st.sidebar.warning(
            "No PDF selected. Upload a PDF or run "
            "`python scripts/download_docs.py` to fetch the sample."
        )

    # Session state for pipelines
    if "current_pdf" not in st.session_state:
        st.session_state["current_pdf"] = None
        st.session_state["rag_pipeline"] = None
        st.session_state["pageindex_pipeline"] = None

    if pdf_path is not None:
        pdf_str = str(pdf_path)
        if st.session_state["current_pdf"] != pdf_str:
            # New document → reset pipelines
            st.session_state["current_pdf"] = pdf_str
            st.session_state["rag_pipeline"] = None
            st.session_state["pageindex_pipeline"] = None

        # Build indexes lazily as needed
        col_build_rag, col_build_pi = st.columns(2)
        if mode in ("RAG only", "Compare (both)"):
            with col_build_rag:
                if st.session_state["rag_pipeline"] is None:
                    with st.spinner("Building RAG index (chunk + embeddings)..."):
                        st.session_state["rag_pipeline"] = _build_rag(pdf_path)
                    st.success("RAG index ready.")
        if mode in ("PageIndex only", "Compare (both)"):
            with col_build_pi:
                if st.session_state["pageindex_pipeline"] is None:
                    with st.spinner("Building PageIndex (tree of sections)..."):
                        st.session_state["pageindex_pipeline"] = _build_pageindex(
                            pdf_path
                        )
                    st.success("PageIndex index ready.")

    st.markdown("---")
    question = st.text_input("Ask a question about this document")
    run = st.button("Run")

    if run:
        if pdf_path is None:
            st.error("Please upload a PDF or use the sample document first.")
            return

        show_rag = mode in ("RAG only", "Compare (both)")
        show_pi = mode in ("PageIndex only", "Compare (both)")

        cols = st.columns(2) if show_rag and show_pi else [st.container()]

        if show_rag:
            with (cols[0] if show_pi else cols[0]):
                st.subheader("Classic RAG")
                rag = st.session_state.get("rag_pipeline")
                if rag is None:
                    st.error("RAG index is not ready.")
                else:
                    with st.spinner("Running RAG..."):
                        answer, metrics = _answer_with_metrics_rag(rag, question)
                    st.markdown("**Answer**")
                    st.write(answer)
                    st.markdown("**Performance**")
                    st.write(
                        f"- Retrieval: `{metrics['retrieval']:.2f}s`  \n"
                        f"- Generation: `{metrics['generation']:.2f}s`  \n"
                        f"- Total: `{metrics['total']:.2f}s`"
                    )

        if show_pi:
            with (cols[1] if show_rag and len(cols) > 1 else cols[0]):
                st.subheader("PageIndex (Vectorless, Reasoning-based)")
                pi = st.session_state.get("pageindex_pipeline")
                if pi is None:
                    st.error("PageIndex index is not ready.")
                else:
                    with st.spinner("Running PageIndex..."):
                        answer, metrics = _answer_with_metrics_pageindex(pi, question)
                    st.markdown("**Answer**")
                    st.write(answer)
                    st.markdown("**Performance**")
                    st.write(
                        f"- Retrieval: `{metrics['retrieval']:.2f}s`  \n"
                        f"- Generation: `{metrics['generation']:.2f}s`  \n"
                        f"- Total: `{metrics['total']:.2f}s`"
                    )

        if show_rag and show_pi:
            st.markdown("---")
            st.markdown("### Comparative summary (per-question)")
            # We don't persist metrics across questions here; this is just current run.
            st.write(
                "For this question, compare which backend was faster and how the "
                "answers differ in detail and faithfulness to the document."
            )


if __name__ == "__main__":
    main()

