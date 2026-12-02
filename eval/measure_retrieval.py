"""
Measure retrieval quality on a fixed, labelled test set: hit rate@k and MRR.

Why this exists next to run_eval.py: run_eval.py scores whatever is in your
local Chroma index against hand-labelled pages. This script is reproducible
from a clean checkout. It chunks the study guide that the live demo on
adityabal.com answers from (eval/corpus/), embeds the chunks and the questions
in eval/retrieval_testset.json, ranks chunks by cosine similarity, and reports:

- hit rate@k: share of questions where a chunk containing the answer passage
  ("evidence") is in the top k (k = 1, 3, 5 by default)
- MRR@k: mean of 1/rank of the first chunk that holds the answer (0 if none
  in the top k), so a hit at rank 1 counts more than a hit at rank 5
- the low-confidence flag: how often in-scope questions fall below the score
  threshold (false alarms) and how often off-topic questions do (catches)

Labels are passages, not chunk ids, so the same test set works for any chunk
size or embedding model. That makes "change one knob, re-run" a fair
comparison.

Presets:
    --preset live   the live demo: section-aware chunks of 1,000 chars with
                    150 overlap (port of adityabal/scripts/rag-ingest.mjs),
                    bge-base-en-v1.5 on Cloudflare Workers AI, threshold 0.45
    --preset repo   this repo's pipeline: 800-char chunks with 150 overlap
                    (src/ingest.py), all-MiniLM-L6-v2, threshold 0.35

Embedders (--embedder):
    workers-ai              Cloudflare Workers AI REST API. Needs
                            CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN
                            (a token with Workers AI read). Free tier: one run
                            is a few hundred neurons of the 10,000 a day.
    sentence-transformers   local model by name (--model), as src/embeddings.py
    onnx-minilm             all-MiniLM-L6-v2 as an ONNX file plus tokenizer.json
                            (--onnx-dir), the same model and pooling as
                            sentence-transformers, for machines without torch

Usage:
    python -m eval.measure_retrieval --preset repo
    python -m eval.measure_retrieval --preset live
    python -m eval.measure_retrieval --preset repo --chunk-size 500 --overlap 100
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TESTSET = ROOT / "eval" / "retrieval_testset.json"

PRESETS = {
    "live": {
        "chunker": "live",
        "chunk_size": 1000,
        "overlap": 150,
        "embedder": "workers-ai",
        "model": "@cf/baai/bge-base-en-v1.5",
        "threshold": 0.45,
    },
    "repo": {
        "chunker": "repo",
        "chunk_size": 800,
        "overlap": 150,
        "embedder": "sentence-transformers",
        "model": "all-MiniLM-L6-v2",
        "threshold": 0.35,
    },
}


# ---------------------------------------------------------------- chunking --

def split_sections(markdown: str) -> list[tuple[str, str]]:
    """Split markdown into (heading, body) on #, ## and ### headings.
    Same rules as splitSections() in adityabal/scripts/rag-ingest.mjs."""
    sections: list[tuple[str, str]] = []
    heading = "Introduction"
    buf: list[str] = []
    for line in markdown.split("\n"):
        m = re.match(r"^(#{1,3})\s+(.*)$", line)
        if m:
            if buf:
                sections.append((heading, "\n".join(buf).strip()))
            heading = m.group(2).strip()
            buf = []
        else:
            buf.append(line)
    if buf:
        sections.append((heading, "\n".join(buf).strip()))
    return [(h, t) for h, t in sections if t]


def split_text(text: str, size: int, overlap: int, snap_window: int) -> list[str]:
    """Fixed character window with overlap, snapped forward to the next space.
    snap_window is 100 in rag-ingest.mjs and 80 in src/ingest.py."""
    if len(text) <= size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        if end < len(text):
            snap = text.find(" ", end)
            if snap != -1 and snap - end < snap_window:
                end = snap
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def chunk_corpus(markdown: str, chunker: str, size: int, overlap: int) -> list[dict]:
    """Both chunkers split per section. 'live' mirrors rag-ingest.mjs exactly.
    'repo' uses src/ingest.py's window (snap within 80 chars); the repo chunks
    PDF pages, and the guide is markdown, so sections stand in for pages."""
    snap = 100 if chunker == "live" else 80
    out = []
    for heading, body in split_sections(markdown):
        for piece in split_text(body, size, overlap, snap):
            out.append({"id": len(out), "heading": heading[:120], "text": piece})
    return out


# --------------------------------------------------------------- embedders --

class WorkersAIEmbedder:
    """Calls the same model the live demo uses, the same way: raw text, no
    query prefix, default pooling."""

    BATCH = 90

    def __init__(self, model: str, pooling: str | None = None):
        self.model = model
        self.pooling = pooling  # None = Workers AI default (mean), as the live demo
        self.account = os.environ.get("CLOUDFLARE_ACCOUNT_ID")
        self.token = os.environ.get("CLOUDFLARE_API_TOKEN")
        if not self.account or not self.token:
            sys.exit("Set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN to use --embedder workers-ai.")

    def embed(self, texts: list[str]) -> np.ndarray:
        url = f"https://api.cloudflare.com/client/v4/accounts/{self.account}/ai/run/{self.model}"
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.BATCH):
            request = {"text": texts[i : i + self.BATCH]}
            if self.pooling:
                request["pooling"] = self.pooling
            body = json.dumps(request).encode()
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                payload = json.load(resp)
            if not payload.get("success", True):
                sys.exit(f"Workers AI error: {payload.get('errors')}")
            vectors.extend(payload["result"]["data"])
        return np.asarray(vectors, dtype="float32")


class SentenceTransformersEmbedder:
    def __init__(self, model: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model)

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=32, normalize_embeddings=True).astype("float32")


class OnnxMiniLMEmbedder:
    """all-MiniLM-L6-v2 exported to ONNX: 256-token truncation, mean pooling
    over the attention mask, L2 normalisation (what sentence-transformers does
    for this model)."""

    def __init__(self, onnx_dir: str):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        d = Path(onnx_dir)
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tok.enable_truncation(max_length=256)
        self.tok.enable_padding(pad_id=0, pad_token="[PAD]")
        self.sess = ort.InferenceSession(str(d / "model.onnx"), providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def embed(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), 32):
            enc = self.tok.encode_batch(texts[i : i + 32])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                feeds["token_type_ids"] = np.zeros_like(ids)
            hidden = self.sess.run(None, feeds)[0]
            m = mask[..., None].astype("float32")
            pooled = (hidden * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)
            out.append(pooled)
        return np.vstack(out).astype("float32")


def make_embedder(name: str, model: str, onnx_dir: str | None, pooling: str | None = None):
    if name == "workers-ai":
        return WorkersAIEmbedder(model, pooling)
    if name == "sentence-transformers":
        return SentenceTransformersEmbedder(model)
    if name == "onnx-minilm":
        if not onnx_dir:
            sys.exit("--onnx-dir is required with --embedder onnx-minilm")
        return OnnxMiniLMEmbedder(onnx_dir)
    sys.exit(f"Unknown embedder: {name}")


def normalise_rows(m: np.ndarray) -> np.ndarray:
    return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-12, None)


# ----------------------------------------------------------------- scoring --

def norm_text(s: str) -> str:
    """Lowercase and collapse anything that isn't a letter or digit, so
    markdown (*, **), quotes and line breaks don't affect matching."""
    return " ".join(re.sub(r"[^0-9a-zà-ž]+", " ", s.lower()).split())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=PRESETS, default="repo")
    p.add_argument("--chunker", choices=["live", "repo"])
    p.add_argument("--chunk-size", type=int)
    p.add_argument("--overlap", type=int)
    p.add_argument("--embedder", choices=["workers-ai", "sentence-transformers", "onnx-minilm"])
    p.add_argument("--model")
    p.add_argument("--onnx-dir", help="folder with model.onnx and tokenizer.json (onnx-minilm)")
    p.add_argument("--threshold", type=float, help="low-confidence score threshold")
    p.add_argument("--ks", default="1,3,5", help="comma-separated k values")
    p.add_argument("--testset", default=str(DEFAULT_TESTSET))
    p.add_argument("--out", help="write per-question results as JSON here")
    p.add_argument("--pooling", choices=["mean", "cls"],
                   help="workers-ai only. Leave unset to match the live demo (Workers AI's default, mean); "
                        "Cloudflare recommends cls for accuracy, but it needs the index re-embedded")
    p.add_argument("--strict", action="store_true",
                   help="count only each question's main evidence passage, not the places the guide repeats it")
    args = p.parse_args()

    cfg = dict(PRESETS[args.preset])
    for key in ("chunker", "chunk_size", "overlap", "embedder", "model", "threshold"):
        val = getattr(args, key)
        if val is not None:
            cfg[key] = val
    ks = sorted(int(k) for k in args.ks.split(","))
    kmax = ks[-1]

    testset = json.loads(Path(args.testset).read_text(encoding="utf-8"))
    corpus = (ROOT / testset["corpus"]).read_text(encoding="utf-8")
    questions = testset["questions"]
    oos = testset.get("out_of_scope", [])

    chunks = chunk_corpus(corpus, cfg["chunker"], cfg["chunk_size"], cfg["overlap"])
    chunk_norm = [norm_text(c["text"]) for c in chunks]

    # Label check: every evidence passage must sit whole inside at least one chunk,
    # or the question can't be hit at any k and the test set needs fixing.
    unreachable = []
    for q in questions:
        evidence = q["evidence"] if isinstance(q["evidence"], list) else [q["evidence"]]
        if args.strict:
            evidence = evidence[:1]
        evs = [norm_text(e) for e in evidence]
        q["_gold"] = {i for i, t in enumerate(chunk_norm) if any(ev in t for ev in evs)}
        if not q["_gold"]:
            unreachable.append(q["id"])

    embedder = make_embedder(cfg["embedder"], cfg["model"], args.onnx_dir, args.pooling)
    t0 = time.time()
    chunk_vecs = normalise_rows(embedder.embed([c["text"] for c in chunks]))
    q_vecs = normalise_rows(embedder.embed([q["question"] for q in questions]))
    o_vecs = normalise_rows(embedder.embed([o["question"] for o in oos])) if oos else None
    secs = time.time() - t0

    sims = q_vecs @ chunk_vecs.T
    rows = []
    for qi, q in enumerate(questions):
        order = np.argsort(-sims[qi])[:kmax]
        rank = next((r + 1 for r, ci in enumerate(order) if int(ci) in q["_gold"]), None)
        rows.append(
            {
                "id": q["id"],
                "difficulty": q.get("difficulty"),
                "question": q["question"],
                "rank": rank,
                "top_score": float(sims[qi][order[0]]),
                "top_heading": chunks[int(order[0])]["heading"],
                "expected_section": q.get("section"),
            }
        )

    n = len(rows)
    hit_rate = {k: sum(1 for r in rows if r["rank"] and r["rank"] <= k) / n for k in ks}
    mrr = sum(1 / r["rank"] for r in rows if r["rank"]) / n
    low_conf_in = sum(1 for r in rows if r["top_score"] < cfg["threshold"])
    oos_rows = []
    if oos:
        o_sims = o_vecs @ chunk_vecs.T
        for oi, o in enumerate(oos):
            oos_rows.append({"id": o["id"], "question": o["question"], "top_score": float(o_sims[oi].max())})
    caught = sum(1 for r in oos_rows if r["top_score"] < cfg["threshold"])

    print()
    print(f"Config: chunker={cfg['chunker']} size={cfg['chunk_size']} overlap={cfg['overlap']} "
          f"embedder={cfg['embedder']} model={cfg['model']} threshold={cfg['threshold']}"
          f"{' labels=strict' if args.strict else ''}")
    print(f"Corpus: {len(chunks)} chunks; {n} questions; embedded in {secs:.1f}s")
    if unreachable:
        print(f"WARNING: evidence not inside any single chunk for {', '.join(unreachable)} (counted as misses)")
    print()
    print(f"{'id':<5}{'rank':>5}  {'score':>6}  question")
    for r in rows:
        rank = str(r["rank"]) if r["rank"] else "-"
        print(f"{r['id']:<5}{rank:>5}  {r['top_score']:>6.3f}  {r['question'][:70]}")
    print()
    for k in ks:
        hits = round(hit_rate[k] * n)
        print(f"Hit rate@{k}: {hit_rate[k]:.0%} ({hits}/{n})")
    print(f"MRR@{kmax}:     {mrr:.2f}")
    print(f"Low-confidence flag on answerable questions: {low_conf_in}/{n} (top score < {cfg['threshold']})")
    if oos_rows:
        scores = ", ".join(f"{r['top_score']:.2f}" for r in oos_rows)
        print(f"Low-confidence flag on off-topic questions:  {caught}/{len(oos_rows)} (top scores {scores})")
    misses = [r for r in rows if not r["rank"] or r["rank"] > 1]
    if misses:
        print("\nNot at rank 1 (top chunk's section -> expected section):")
        for r in misses:
            print(f"  {r['id']} rank {r['rank'] or '>' + str(kmax)}: {r['top_heading'][:45]} -> {r['expected_section'][:45]}")
    print()

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(
                {
                    "config": cfg,
                    "chunks": len(chunks),
                    "hit_rate": {str(k): v for k, v in hit_rate.items()},
                    "mrr": mrr,
                    "low_confidence_answerable": low_conf_in,
                    "low_confidence_off_topic": caught,
                    "questions": rows,
                    "off_topic": oos_rows,
                },
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
