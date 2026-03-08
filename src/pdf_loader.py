"""Load and chunk PDFs; extract by-page text for PageIndex-style indexing."""
from pathlib import Path
from typing import List, Tuple

import pymupdf


def load_pdf_pages(pdf_path: str | Path) -> List[Tuple[str, int]]:
    """Load PDF and return list of (page_text, page_number). Page numbers 1-based."""
    doc = pymupdf.open(pdf_path)
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text()
        pages.append((text, i + 1))
    doc.close()
    return pages


def chunk_text(
    text: str,
    chunk_size: int = 1500,
    overlap: int = 200,
) -> List[str]:
    """Split text into overlapping chunks (by character count)."""
    if not text or chunk_size <= 0:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk.strip())
        start = end - overlap if overlap < chunk_size else end
    return chunks


def chunk_pdf_for_rag(pdf_path: str | Path, chunk_size: int = 1500, overlap: int = 200) -> List[Tuple[str, dict]]:
    """Extract full text from PDF and return list of (chunk_text, metadata)."""
    pages = load_pdf_pages(pdf_path)
    full_text = "\n\n".join(p[0] for p in pages)
    chunks = chunk_text(full_text, chunk_size=chunk_size, overlap=overlap)
    meta = {"source": str(pdf_path), "chunk_id": 0}
    return [(c, {**meta, "chunk_id": i}) for i, c in enumerate(chunks)]
