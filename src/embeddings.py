"""
Embedding generation.

Decision: local sentence-transformers model (all-MiniLM-L6-v2) instead of an
embeddings API. This is a deliberate product tradeoff, not just a cost save:
- Zero marginal cost and no rate limits while iterating on chunking strategy
- Works fully offline once the model is downloaded (~80MB)
- 384-dim vectors keep the local Chroma index small and fast

Tradeoff: MiniLM is weaker than OpenAI/Voyage embeddings on nuanced semantic
matching. For a portfolio project the gap doesn't matter; for production,
this is the first thing documented as a candidate to swap (see
docs/architecture.md -> "What I'd change for production").
"""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = "all-MiniLM-L6-v2"


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed a batch of texts. Returns an (n, dim) float32 array."""
        return self._model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,  # so cosine similarity == dot product
        ).astype("float32")

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]
