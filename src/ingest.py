"""
PDF ingestion: extract text page-by-page, then split into overlapping chunks.

Design decisions (see docs/architecture.md for the full write-up):
- We track page numbers per chunk so answers can cite "page 4" instead of a
  vague "somewhere in the document" -- this is the single biggest driver of
  user trust in a RAG chatbot.
- Chunking is hand-rolled (no LangChain TextSplitter) so the tradeoffs are
  explicit and easy to explain: fixed character window with overlap, snapped
  to whitespace boundaries so we don't cut words in half.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

DEFAULT_CHUNK_SIZE = 800  # characters, not tokens -- simple and good enough for MiniLM's 256-token window
DEFAULT_CHUNK_OVERLAP = 150


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source: str  # original filename
    page: int  # 1-indexed page number


def load_pdf_pages(path: str | Path) -> list[tuple[int, str]]:
    """Return a list of (page_number, page_text) tuples, 1-indexed."""
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            pages.append((i, text))
    return pages


def _split_page(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Slide a window over `text`, snapping breakpoints to whitespace so we
    never cut a word in half. Returns overlapping chunks."""
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end < len(text):
            # snap forward to the next whitespace so we don't split mid-word
            snap = text.find(" ", end)
            if snap != -1 and snap - end < 80:
                end = snap
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - overlap
    return [c for c in chunks if c]


def chunk_pdf(
    path: str | Path,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    """Load a PDF and return a flat list of Chunk objects with page tracking."""
    path = Path(path)
    pages = load_pdf_pages(path)

    chunks: list[Chunk] = []
    for page_num, page_text in pages:
        for i, piece in enumerate(_split_page(page_text, chunk_size, overlap)):
            chunks.append(
                Chunk(
                    chunk_id=f"{path.stem}-p{page_num}-c{i}",
                    text=piece,
                    source=path.name,
                    page=page_num,
                )
            )
    return chunks


def chunk_pdfs(paths: list[str | Path], **kwargs) -> list[Chunk]:
    """Convenience wrapper for ingesting multiple PDFs at once."""
    all_chunks: list[Chunk] = []
    for p in paths:
        all_chunks.extend(chunk_pdf(p, **kwargs))
    return all_chunks
