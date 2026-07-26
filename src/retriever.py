"""
Retrieval layer: embed the query, pull top-k chunks, and flag low-confidence
results instead of silently answering from weak context.

Product decision: MIN_RELEVANCE_SCORE exists because the #1 failure mode of
demo RAG chatbots is confidently answering questions the source PDFs don't
actually cover. If the best match scores below the threshold, the caller
should tell the user "I couldn't find this in your documents" rather than
let the LLM guess. See docs/architecture.md -> "Hallucination guardrail".
"""

from __future__ import annotations

from dataclasses import dataclass

from src.embeddings import Embedder
from src.vectorstore import VectorStore

DEFAULT_K = 5
DEFAULT_MIN_SCORE = 0.35


@dataclass
class RetrievalResult:
    chunks: list[dict]
    top_score: float
    is_confident: bool


def retrieve(
    query: str,
    embedder: Embedder,
    store: VectorStore,
    k: int = DEFAULT_K,
    min_score: float = DEFAULT_MIN_SCORE,
) -> RetrievalResult:
    query_embedding = embedder.embed_one(query)
    chunks = store.query(query_embedding, k=k)

    top_score = chunks[0]["score"] if chunks else 0.0
    return RetrievalResult(
        chunks=chunks,
        top_score=top_score,
        is_confident=top_score >= min_score,
    )
