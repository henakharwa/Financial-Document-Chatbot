"""Classic vector-based RAG: chunk → embed → similarity search → generate."""
from pathlib import Path
from typing import List, Optional

import numpy as np

from .config import CHUNK_OVERLAP, CHUNK_SIZE, DATA_DIR, INDEX_DIR, TOP_K_RAG
from .embeddings import embed_query, embed_texts
from .llm import call_gemini
from .pdf_loader import chunk_pdf_for_rag


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a_n = np.array(a, dtype=float)
    b_n = np.array(b, dtype=float)
    return float(np.dot(a_n, b_n) / (np.linalg.norm(a_n) * np.linalg.norm(b_n) + 1e-9))


class RAGPipeline:
    """Classic RAG: embeddings + top-k retrieval + LLM generation."""

    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
        top_k: int = TOP_K_RAG,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.chunks: List[str] = []
        self.metadata: List[dict] = []
        self.embeddings: Optional[np.ndarray] = None
        self.source_path: Optional[Path] = None

    def index_pdf(self, pdf_path: str | Path) -> None:
        """Chunk PDF, compute embeddings, store in memory."""
        pdf_path = Path(pdf_path)
        if not pdf_path.is_file():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        pairs = chunk_pdf_for_rag(pdf_path, chunk_size=self.chunk_size, overlap=self.chunk_overlap)
        self.chunks = [p[0] for p in pairs]
        self.metadata = [p[1] for p in pairs]
        self.source_path = pdf_path
        if not self.chunks:
            return
        vecs = embed_texts(self.chunks)
        self.embeddings = np.array(vecs, dtype=np.float32)

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[str]:
        """Return top-k chunk texts by similarity."""
        k = top_k or self.top_k
        if not self.embeddings or not self.chunks:
            return []
        q_vec = np.array(embed_query(query), dtype=np.float32)
        sims = np.array([_cosine_similarity(q_vec, row) for row in self.embeddings])
        top_indices = np.argsort(sims)[::-1][:k]
        return [self.chunks[i] for i in top_indices]

    def query(self, question: str, top_k: Optional[int] = None) -> str:
        """Retrieve context and generate answer."""
        context_chunks = self.retrieve(question, top_k=top_k)
        context = "\n\n---\n\n".join(context_chunks)
        prompt = f"""Answer the question based only on the following context from a financial document.

Context:
{context}

Question: {question}

Provide a clear, concise answer. If the context does not contain enough information, say so."""
        return call_gemini(prompt)
