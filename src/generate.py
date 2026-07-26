"""
Answer generation via the Claude API, grounded in retrieved chunks.

The prompt is deliberately strict: the model is instructed to answer only
from the provided context and to cite (source, page) for every claim. This
is the difference between a "chatbot that uses PDFs" and a "chatbot you can
actually trust" -- the second one is the product a PM should be building.
"""

from __future__ import annotations

import os

import anthropic

DEFAULT_MODEL = "claude-sonnet-4-5-20250929"

SYSTEM_PROMPT = """You are a document assistant. Answer the user's question using ONLY the
context excerpts provided below. Follow these rules strictly:

1. If the answer is not contained in the context, say so plainly -- do not guess or use
   outside knowledge.
2. Every factual claim must include an inline citation in the form (source, p.N),
   using the source and page number given with each excerpt.
3. Be concise. Do not repeat the context verbatim; synthesize an answer.
4. If excerpts conflict, point out the conflict rather than picking one silently.
"""


def _client() -> anthropic.Anthropic:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    return anthropic.Anthropic(api_key=api_key)


def build_context(chunks: list[dict]) -> str:
    blocks = []
    for c in chunks:
        blocks.append(f"[{c['source']}, p.{c['page']}, relevance={c['score']:.2f}]\n{c['text']}")
    return "\n\n---\n\n".join(blocks)


def generate_answer(
    query: str,
    chunks: list[dict],
    model: str | None = None,
    max_tokens: int = 800,
) -> str:
    if not chunks:
        return "I couldn't find anything relevant to that question in the uploaded documents."

    context = build_context(chunks)
    user_message = f"Context excerpts:\n\n{context}\n\n---\n\nQuestion: {query}"

    client = _client()
    response = client.messages.create(
        model=model or os.environ.get("CLAUDE_MODEL", DEFAULT_MODEL),
        max_tokens=max_tokens,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )
    return response.content[0].text
