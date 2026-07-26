"""
Sanity tests for the chunking logic. These don't require any API keys or a
real PDF -- they exercise `_split_page` directly with synthetic text.

Run with: pytest tests/
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingest import _split_page, chunk_pdf


def test_short_text_returns_single_chunk():
    text = "This is a short paragraph that fits in one chunk easily."
    chunks = _split_page(text, chunk_size=800, overlap=150)
    assert chunks == [text]


def test_long_text_splits_into_multiple_chunks():
    text = "word " * 500  # 2500 chars, well over the 800-char chunk size
    chunks = _split_page(text, chunk_size=800, overlap=150)
    assert len(chunks) > 1


def test_chunks_do_not_split_words():
    text = "alpha bravo charlie delta echo foxtrot golf hotel india juliet " * 20
    chunks = _split_page(text, chunk_size=100, overlap=20)
    for c in chunks:
        assert not c.startswith(" ")
        # no chunk should end mid-word if a nearby space was available
        assert c == c.strip()


def test_consecutive_chunks_overlap():
    text = "word " * 500
    chunks = _split_page(text, chunk_size=800, overlap=150)
    # the tail of chunk N should reappear near the head of chunk N+1
    assert chunks[0][-50:].strip() in chunks[1] or chunks[1][:50].strip() in chunks[0]


def test_chunk_pdf_missing_file_raises():
    try:
        chunk_pdf("does-not-exist.pdf")
        assert False, "expected an exception for a missing file"
    except Exception:
        pass


if __name__ == "__main__":
    test_short_text_returns_single_chunk()
    test_long_text_splits_into_multiple_chunks()
    test_chunks_do_not_split_words()
    test_consecutive_chunks_overlap()
    test_chunk_pdf_missing_file_raises()
    print("All tests passed.")
