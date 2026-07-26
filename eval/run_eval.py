"""
Retrieval evaluation harness.

This is the artifact that separates "I built a chatbot" from "I built a
chatbot and I know whether it works." It measures retrieval quality, not
answer quality (answer quality needs an LLM judge or human review, which is
a reasonable v2 addition -- see docs/architecture.md).

Metric: hit-rate@k -- for each question, was the expected (source, page)
present anywhere in the top-k retrieved chunks? This isolates the retrieval
step from the generation step, so a bad score tells you specifically whether
to tune chunk size, k, or the embedding model.

Usage:
    python -m eval.run_eval [--k 5]

Requires documents to already be ingested into chroma_db/ (via the Streamlit
app) and eval/eval_questions.json to be filled in with real questions.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embeddings import Embedder
from src.retriever import retrieve
from src.vectorstore import VectorStore

EVAL_FILE = Path(__file__).parent / "eval_questions.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=5, help="top-k chunks to retrieve")
    args = parser.parse_args()

    data = json.loads(EVAL_FILE.read_text())
    questions = data.get("questions", [])

    if not questions:
        print(
            "No eval questions found. Add entries to eval/eval_questions.json "
            "(see _example_entry for the format) after ingesting your PDF(s)."
        )
        return

    embedder = Embedder()
    store = VectorStore(persist_dir="chroma_db")

    if store.count() == 0:
        print("Vector store is empty. Ingest documents via the Streamlit app first.")
        return

    hits = 0
    rows = []
    for q in questions:
        result = retrieve(q["question"], embedder, store, k=args.k, min_score=0.0)
        hit = any(
            c["source"] == q["expected_source"] and c["page"] == q["expected_page"]
            for c in result.chunks
        )
        hits += hit
        rows.append((q["question"], hit, result.top_score))

    print(f"\n{'Question':<60} {'Hit':<6} {'Top score'}")
    print("-" * 80)
    for question, hit, score in rows:
        label = question if len(question) <= 57 else question[:57] + "..."
        print(f"{label:<60} {'✅' if hit else '❌':<6} {score:.3f}")

    hit_rate = hits / len(questions)
    print("-" * 80)
    print(f"Hit-rate@{args.k}: {hit_rate:.0%} ({hits}/{len(questions)})\n")


if __name__ == "__main__":
    main()
