# PDF RAG Chatbot

A retrieval-augmented chatbot that answers questions grounded in PDFs you
upload, with page-level citations and a built-in confidence guardrail
against hallucination. Built to demonstrate applied AI/LLM product thinking,
not just API integration.

## Problem

"Chat with your PDF" demos are everywhere, and most of them share the same
failure mode: they answer confidently even when the source document doesn't
contain the answer, and they don't tell you *where* an answer came from. A
chatbot nobody can verify isn't a product, it's a toy. This project treats
those two failure modes as the actual problem to solve, not an afterthought.

## What it does

- Upload one or more PDFs, ask questions in a chat interface
- Every answer cites the specific source file and page it came from
- If retrieval confidence is low, the UI tells you instead of guessing
- Includes a retrieval-quality eval harness (`eval/run_eval.py`) so
  "does this actually work" has a measurable answer, not a vibe

## Architecture

See [`docs/architecture.md`](docs/architecture.md) for the full diagram and
decision log — chunking strategy, why local embeddings, why Chroma, why the
hallucination guardrail exists, and what I'd change for a production version.

## Setup

```bash
git clone <your-repo-url>
cd rag-pdf-chatbot
pip install -r requirements.txt

cp .env.example .env
# edit .env and add your ANTHROPIC_API_KEY (https://console.anthropic.com/)

streamlit run app.py
```

The first run downloads the local embedding model (~80MB) — this only
happens once.

## Usage

1. Upload one or more PDFs in the sidebar and click **Ingest documents**
2. Ask a question in the chat box
3. Expand **Sources** under any answer to see exactly which pages it drew from
4. Adjust `k` (chunks retrieved) and the minimum relevance score in the
   sidebar to see how retrieval quality changes in real time

## Evaluating retrieval quality

After ingesting a PDF, add a few question/expected-page pairs to
[`eval/eval_questions.json`](eval/eval_questions.json) and run:

```bash
python -m eval.run_eval --k 5
```

This reports hit-rate@k: whether the page that actually contains the answer
showed up in the top-k retrieved chunks. It's the fastest way to tell
whether a bad answer is a retrieval problem or a prompting problem.

## Project structure

```
rag-pdf-chatbot/
├── app.py                  # Streamlit UI
├── src/
│   ├── ingest.py            # PDF text extraction + chunking
│   ├── embeddings.py        # Local sentence-transformer embeddings
│   ├── vectorstore.py       # Chroma wrapper
│   ├── retriever.py         # Top-k retrieval + confidence threshold
│   └── generate.py          # Claude API call + grounded-answer prompt
├── eval/
│   ├── eval_questions.json  # Retrieval eval question set
│   └── run_eval.py          # Hit-rate@k scoring script
├── docs/
│   └── architecture.md      # Diagram + full decision log
└── tests/
    └── test_ingest.py       # Chunking sanity tests
```

## Limitations & next steps

Documented in full in [`docs/architecture.md`](docs/architecture.md#what-id-change-for-production).
Short version: local embeddings trade some retrieval quality for zero cost
and offline operation; there's no answer-quality eval yet (only retrieval
hit-rate); and scanned PDFs without a text layer are currently skipped
rather than OCR'd.

## Stack

Python · Streamlit · Anthropic Claude API · ChromaDB · sentence-transformers · pypdf
