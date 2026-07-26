"""
Thin wrapper around a local Chroma persistent collection.

Decision: Chroma over Pinecone/Weaviate. This is a single-user portfolio demo,
not a multi-tenant production service -- a local, free, zero-ops vector store
is the right tool for the job. Swapping to a hosted store later is a ~20 line
change contained entirely to this file, which is the point of wrapping it.
"""

from __future__ import annotations

import chromadb

from src.ingest import Chunk

COLLECTION_NAME = "pdf_chunks"


class VectorStore:
    def __init__(self, persist_dir: str = "chroma_db"):
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[Chunk], embeddings) -> None:
        if not chunks:
            return
        self._collection.add(
            ids=[c.chunk_id for c in chunks],
            embeddings=[e.tolist() for e in embeddings],
            documents=[c.text for c in chunks],
            metadatas=[{"source": c.source, "page": c.page} for c in chunks],
        )

    def query(self, query_embedding, k: int = 5) -> list[dict]:
        """Returns a list of dicts: {text, source, page, distance, score}.
        `score` is cosine similarity in [0, 1], higher = more relevant
        (converted from Chroma's cosine *distance*, which is 1 - similarity)."""
        results = self._collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=k,
        )
        out = []
        if not results["ids"] or not results["ids"][0]:
            return out
        for i in range(len(results["ids"][0])):
            distance = results["distances"][0][i]
            out.append(
                {
                    "text": results["documents"][0][i],
                    "source": results["metadatas"][0][i]["source"],
                    "page": results["metadatas"][0][i]["page"],
                    "distance": distance,
                    "score": max(0.0, 1.0 - distance),
                }
            )
        return out

    def count(self) -> int:
        return self._collection.count()

    def reset(self) -> None:
        self._client.delete_collection(COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
