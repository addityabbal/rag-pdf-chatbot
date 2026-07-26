# Architecture & Decision Log

## System diagram

```
                 ┌──────────────┐
   PDF upload →  │   ingest.py  │  extract text per page (pypdf)
                 └──────┬───────┘  split into overlapping chunks
                        ▼
                 ┌──────────────┐
                 │ embeddings.py│  MiniLM sentence embeddings (local)
                 └──────┬───────┘
                        ▼
                 ┌──────────────┐
                 │vectorstore.py│  Chroma (local, persistent)
                 └──────┬───────┘
                        │
   Question   →  ┌──────┴───────┐
                 │ retriever.py │  embed query → top-k chunks
                 └──────┬───────┘  + confidence threshold
                        ▼
                 ┌──────────────┐
                 │ generate.py  │  Claude API, strict grounded-answer
                 └──────┬───────┘  prompt with citations
                        ▼
                   Answer + sources
                   (Streamlit UI)
```

## Decisions and why

**Hand-rolled pipeline instead of LangChain/LlamaIndex.**
A framework would have shipped faster, but the point of this project is to
demonstrate I understand what's happening at each step, not that I can wire
up a library. Every stage (chunking, embedding, retrieval, prompting) is
~50-100 lines of plain Python I can explain line by line.

**Chunk size 800 chars / 150 overlap, snapped to whitespace.**
MiniLM's effective context is ~256 tokens (~1000-1200 chars), so 800 leaves
headroom without truncation. Overlap prevents an answer that straddles a
chunk boundary from losing context on either side. This is a first guess,
not a tuned value — `eval/run_eval.py` exists specifically so this number
can be justified with data instead of intuition once real PDFs are in.

**Local embeddings (sentence-transformers) instead of an embeddings API.**
Zero cost, no rate limits, works offline. The tradeoff is retrieval quality
vs. a stronger model like OpenAI's `text-embedding-3-small` or Voyage. For a
portfolio demo this is the right call; for a production system serving real
users, it's the first knob I'd revisit — swapping it is isolated to
`embeddings.py`.

**Chroma instead of a hosted vector DB (Pinecone, Weaviate).**
This is a single-user local demo. A hosted vector DB adds infra and cost
with no benefit at this scale. `vectorstore.py` wraps all Chroma calls so
swapping backends later doesn't touch the rest of the pipeline.

**Hallucination guardrail via a relevance-score threshold.**
The most common RAG demo failure is a confident, well-written answer to a
question the source documents never covered. `retriever.py` flags when the
top retrieved chunk's score falls below a threshold, and the UI surfaces
that to the user instead of hiding it. This is a product decision as much as
a technical one: an honest "I don't know" beats a fluent wrong answer.

**Citations are mandatory, not optional.**
The system prompt in `generate.py` requires every claim to cite
`(source, p.N)`. Answers without a way to verify them against the source
document aren't trustworthy enough to ship, even for a demo.

**Retrieval eval is separate from answer-quality eval.**
`eval/run_eval.py` measures hit-rate@k — did the right page show up in the
top-k retrieved chunks — independent of whether the LLM's prose is any good.
This isolates failures: a low hit-rate means fix chunking/k/embeddings; a
high hit-rate with bad answers means fix the prompt.

## What I'd change for production

- Swap local embeddings for a stronger hosted model once query volume
  justifies the cost, and re-run `eval/run_eval.py` before/after to quantify
  the lift.
- Add an LLM-as-judge pass over generated answers (faithfulness + relevance
  scoring), not just retrieval hit-rate.
- Move Chroma to a hosted vector DB and add multi-tenant document namespaces.
- Add streaming responses in the UI instead of waiting for the full answer.
- Add OCR fallback (e.g. `pytesseract`) for scanned PDFs with no extractable
  text layer — `ingest.py` currently silently skips pages with empty text.
