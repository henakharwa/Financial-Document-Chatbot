"""Gemini text embeddings for RAG (free tier)."""
import time
from typing import List

import google.generativeai as genai

from .config import GEMINI_API_KEY, GEMINI_EMBED_MODEL

genai.configure(api_key=GEMINI_API_KEY)


def _embed_single(text: str, model: str, task: str) -> List[float]:
    """Embed one string. Returns vector."""
    result = genai.embed_content(
        model=f"models/{model}",
        content=text,
        task_type=task,
    )
    if hasattr(result, "embedding"):
        return list(result.embedding)
    if hasattr(result, "embeddings") and result.embeddings:
        e = result.embeddings[0]
        return list(e.values) if hasattr(e, "values") else list(e)
    return []


def embed_texts(texts: List[str], model: str = GEMINI_EMBED_MODEL) -> List[List[float]]:
    """Embed a list of texts. Returns list of embedding vectors. Batches in chunks to avoid rate limits."""
    if not texts:
        return []
    out = []
    batch_size = 50
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        try:
            result = genai.embed_content(
                model=f"models/{model}",
                content=batch,
                task_type="retrieval_document",
            )
            if hasattr(result, "embeddings") and result.embeddings:
                for e in result.embeddings:
                    out.append(list(e.values) if hasattr(e, "values") else list(e))
            elif hasattr(result, "embedding"):
                # Single embedding (e.g. one text in batch)
                out.append(list(result.embedding))
            else:
                for t in batch:
                    out.append(_embed_single(t, model, "retrieval_document"))
        except Exception:
            for t in batch:
                out.append(_embed_single(t, model, "retrieval_document"))
    return out


def embed_query(query: str, model: str = GEMINI_EMBED_MODEL) -> List[float]:
    """Embed a single query string."""
    return _embed_single(query, model, "retrieval_query")


def embed_texts_timed(texts: List[str], model: str = GEMINI_EMBED_MODEL) -> tuple[List[List[float]], float]:
    """Embed texts and return (embeddings, latency_seconds)."""
    t0 = time.perf_counter()
    emb = embed_texts(texts, model=model)
    return emb, time.perf_counter() - t0
