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

<!-- how-i-built-it:start -->
## How I built it

The questions I'd expect with the laptop closed, answered. Also on [adityabal.com](https://adityabal.com/projects/pdf-rag-chatbot#how-i-built-it).

The end-to-end steps describe the live demo on adityabal.com, which answers about one fixed document on Cloudflare Workers AI. This repo is the open-source version described under Architecture above.

### How does it work, end to end?

1. Ahead of time, a script split the study guide into 1,000-character chunks with 150 overlap, put their embeddings in a Vectorize index and their text in D1 under the same ids.
2. A visitor asks a question of up to 400 characters, after the same guard as the other demos: origin check, per-IP limit, Turnstile, kill switch and daily cap.
3. The question is embedded with bge-base-en-v1.5 on Workers AI, and Vectorize returns the 5 closest chunks.
4. Their text and section headings are read from D1. If the best match scores below 0.45, the answer is flagged as low confidence.
5. Llama 3.3 70B streams an answer that must cite the section behind every claim, with the sources and the confidence flag.

### Why this stack?

- **Pipeline: Hand-rolled chunking, embedding, retrieval and prompting, no LangChain or LlamaIndex.** A framework would have shipped faster, but the point is to show I understand every step. Each stage is plain code I can explain line by line.
- **Open-source embeddings: Local MiniLM (all-MiniLM-L6-v2), not an embeddings API.** Zero cost, no rate limits, works offline. The trade-off is retrieval quality, and it's the first thing I'd revisit.
- **Open-source answers: The Claude API in a Streamlit interface.** It's meant to be cloned and run on your own PDFs. Streamlit keeps the whole app in Python next to the pipeline, with no front end to build, and Claude answers from a strict 'only from context, cite every claim' prompt, which is the core of the product.
- **Live demo: Workers AI for embeddings and answers.** The live demo runs on the same Cloudflare account as the site, so it needs no third-party key and shares the free 10,000 neurons a day with the other demos. Local MiniLM and Chroma can't run inside a Worker, so hosted pieces replaced them.

### Which database, and why?

- **Chroma (open source)** holds chunk embeddings, locally and persistently. It's a single-user local demo; a hosted vector database adds infrastructure and cost with no benefit at this scale.
- **Vectorize (live)** holds the embeddings of the study guide's chunks. It sits next to Workers AI and D1 on the same account, reached through a binding with no extra service or key. For one fixed document, a hosted multi-tenant vector database would be cost and setup with no benefit.
- **D1 (live)** holds each chunk's text and section heading, keyed by the same id as its vector. Vectorize holds vectors and small metadata, not full chunk text. One id joins the two, and D1 was already there for the demo guard.

### Why these design decisions?

- **Citations are mandatory.** Answers that can't be checked against the document aren't trustworthy enough to ship, even for a demo.
- **A relevance threshold that flags weak matches.** An honest 'I don't know' beats a fluent wrong answer.
- **One fixed document in the live demo, no uploads.** There is no upload surface to secure.
- **Retrieval is evaluated separately from answers.** A low hit rate means fix chunking or embeddings; a high hit rate with bad answers means fix the prompt.
- **800-character chunks with 150 overlap in the open-source version.** MiniLM reads about 256 tokens, so 800 characters leaves headroom. It's a first guess, and the eval harness exists to replace it with data.

### What AI did, and what I decided

Claude Code helped write the code. My calls were to hand-roll the pipeline so I can explain every step, to make citations and the 'I don't know' threshold non-negotiable, and to evaluate retrieval separately from answer quality.

### What I'd change

- Swap local embeddings for a stronger hosted model once volume justifies it, and re-run the evaluation before and after.
- Add an LLM-as-judge pass for faithfulness and relevance, not just retrieval hit rate.
- Move to a hosted vector database with a namespace per tenant.
- Add OCR for scanned PDFs with no text layer.
<!-- how-i-built-it:end -->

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

For a reproducible benchmark that needs no ingestion, `eval/measure_retrieval.py`
scores a fixed 30-question test set on the study guide behind the live demo,
reporting hit rate@1/3/5 and MRR. On this repo's pipeline (MiniLM, 800-character
chunks) it measures 87% hit rate@5 and MRR 0.76. Details, caveats and commands
are in [`eval/RETRIEVAL_EVAL.md`](eval/RETRIEVAL_EVAL.md).

```bash
python -m eval.measure_retrieval --preset repo   # this repo's pipeline
python -m eval.measure_retrieval --preset live   # live demo, needs Cloudflare credentials
```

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
