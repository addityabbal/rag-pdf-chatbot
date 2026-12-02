# Retrieval evaluation: hit rate@k and MRR

This measures one thing: when someone asks a question, does retrieval put a
chunk that holds the answer in front of the model? It doesn't judge the
answer's wording, which needs a separate faithfulness check.

## What's in here

| File | What it is |
|---|---|
| `corpus/vedas-geeta-study-guide.md` | The study guide the live demo on adityabal.com answers from, copied from `adityabal/data/rag/` |
| `retrieval_testset.json` | 30 questions a visitor might ask, each with the passage(s) that answer it, plus 5 off-topic questions |
| `measure_retrieval.py` | Chunks the guide, embeds chunks and questions, ranks by cosine similarity, and scores |

**How a hit is judged.** Each question carries one or more short verbatim
passages from the guide that answer it on their own. A retrieved chunk is a
hit if it contains one of them (case, punctuation and markdown ignored).
Because the labels are passages, not chunk ids, the same test set scores any
chunk size or model, so "change one knob, re-run" is a fair comparison. Every
passage was checked to appear exactly once in the guide.

**Metrics.** Hit rate@k is the share of questions with a correct chunk in the
top k. MRR@5 averages 1/rank of the first correct chunk (0 if none in the top
5), so rank 1 counts more than rank 5. The script also reports how often the
low-confidence flag fires on answerable questions (false alarms) and on
off-topic ones (catches).

## Results so far (2 December 2026)

Measured for the **open-source pipeline** in this repo: all-MiniLM-L6-v2,
800-character chunks with 150 overlap, 30 questions.

| Metric | Result |
|---|---|
| Hit rate@1 | 70% (21/30) |
| Hit rate@3 | 83% (25/30) |
| Hit rate@5 | 87% (26/30) |
| MRR@5 | 0.76 |
| Low-confidence flag (0.35) on answerable questions | 0/30 |
| Low-confidence flag (0.35) on off-topic questions | 4/5 |

Notes you should know before quoting these:

- **Labels.** The first run used one answer passage per question and gave
  57% / 70% / 77% at k = 1/3/5 (MRR 0.64). That undercounted: the guide
  repeats many answers in other sections (the glossary, the tables, Part C),
  and retrieval often found those. I then searched the whole guide for each
  question's key terms and added every other passage that answers the
  question on its own (12 of the 30 questions gained one). `--strict` reproduces
  the first, stricter numbers.
- **Sample size.** With 30 questions one question is about 3 points, so
  treat differences under about 10 points between configurations as noise.
- **Embedding runtime.** Run here with the same all-MiniLM-L6-v2 weights as
  an ONNX file (mean pooling, 256-token limit, normalised), because the
  sandbox couldn't download the sentence-transformers copy. Running with
  `--embedder sentence-transformers` should match closely; worth one run to
  confirm.
- **Corpus.** The repo chunks PDFs page by page. The guide is markdown, so
  sections stand in for pages. Chunk size and overlap are the repo's.
- **The misses.** Two are in the right section but the wrong chunk (the
  Yajur Veda's calves, Bankei's temple story). Two land on a neighbouring
  section that discusses the topic without the answer (the three gates to
  hell, the well-in-a-flood comparison). The one off-topic question that got
  past the flag was about the Buddha, whom the guide mentions.

Same model, other chunk settings (all-MiniLM-L6-v2):

| Chunks | Hit@1 | Hit@3 | Hit@5 | MRR@5 |
|---|---|---|---|---|
| 500 / 100 | 50% | 73% | 80% | 0.62 |
| 800 / 150 (repo default) | 70% | 83% | 87% | 0.76 |
| 1,000 / 150, live demo's chunker | 63% | 77% | 87% | 0.72 |
| 1,200 / 200 | 67% | 83% | 83% | 0.74 |

**Not yet measured: the live demo** (bge-base-en-v1.5 on Workers AI). It
needs a Cloudflare API call, so it's the next step below. The script's
`live` chunker reproduces `adityabal/scripts/rag-ingest.mjs` exactly (same
189 chunks, same text), and it calls the model the same way the demo does.

## How to run it

```bash
pip install -r requirements.txt
```

Open-source pipeline (free, local):

```bash
python -m eval.measure_retrieval --preset repo
```

Live demo (Workers AI, free tier; one run is a few hundred neurons of the
10,000 a day the demos share). Create an API token with Workers AI read
permission in the Cloudflare dashboard, then:

```bash
export CLOUDFLARE_ACCOUNT_ID=<your account id>
export CLOUDFLARE_API_TOKEN=<token with Workers AI read>
python -m eval.measure_retrieval --preset live --out eval/results/live.json
```

On Windows PowerShell, set the two variables with
`$env:CLOUDFLARE_ACCOUNT_ID="..."` and `$env:CLOUDFLARE_API_TOKEN="..."`.

Useful variations:

```bash
python -m eval.measure_retrieval --preset repo --strict            # main passage only
python -m eval.measure_retrieval --preset repo --chunk-size 500 --overlap 100
python -m eval.measure_retrieval --preset live --pooling cls       # Cloudflare's recommended pooling
```

`--pooling cls` answers "would switching pooling help?". Using it in
production means re-embedding the Vectorize index, since cls and mean
vectors can't be mixed.

## Adding questions

Add an entry to `retrieval_testset.json` with a `question` and an
`evidence` list. Copy each passage verbatim from the guide, keep it short
(one clause) so it can't straddle two chunks, and list every place the guide
answers the question. The script warns if a passage doesn't fit inside any
single chunk.
