"""
Streamlit UI: upload PDFs, ask questions, get grounded answers with citations.

Run with: streamlit run app.py
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.embeddings import Embedder
from src.generate import generate_answer
from src.ingest import chunk_pdf
from src.retriever import DEFAULT_K, DEFAULT_MIN_SCORE, retrieve
from src.vectorstore import VectorStore

load_dotenv()

st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📄", layout="wide")


@st.cache_resource
def get_embedder() -> Embedder:
    return Embedder()


@st.cache_resource
def get_store() -> VectorStore:
    return VectorStore(persist_dir="chroma_db")


def ingest_uploaded_files(files) -> int:
    embedder = get_embedder()
    store = get_store()
    total_chunks = 0

    with tempfile.TemporaryDirectory() as tmpdir:
        for f in files:
            tmp_path = Path(tmpdir) / f.name
            tmp_path.write_bytes(f.getvalue())

            chunks = chunk_pdf(tmp_path)
            if not chunks:
                continue
            embeddings = embedder.embed([c.text for c in chunks])
            store.add_chunks(chunks, embeddings)
            total_chunks += len(chunks)

    return total_chunks


# ---- Sidebar: ingestion ----
with st.sidebar:
    st.header("📄 Upload PDFs")
    uploaded_files = st.file_uploader(
        "Add one or more PDFs to the knowledge base",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Ingest documents", type="primary"):
        with st.spinner("Extracting text, chunking, and embedding..."):
            n = ingest_uploaded_files(uploaded_files)
        st.success(f"Indexed {n} chunks from {len(uploaded_files)} file(s).")

    st.divider()
    store = get_store()
    st.caption(f"Vector store: {store.count()} chunks indexed")

    if st.button("Clear knowledge base"):
        store.reset()
        st.rerun()

    st.divider()
    with st.expander("Retrieval settings"):
        k = st.slider("Chunks to retrieve (k)", 1, 10, DEFAULT_K)
        min_score = st.slider("Minimum relevance score", 0.0, 1.0, DEFAULT_MIN_SCORE, 0.05)

# ---- Main: chat ----
st.title("PDF RAG Chatbot")
st.caption("Ask questions grounded in the PDFs you've uploaded. Every answer cites its source.")

if not os.environ.get("ANTHROPIC_API_KEY"):
    st.warning("ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.markdown(f"**{s['source']}, p.{s['page']}** (score {s['score']:.2f})")
                    st.caption(s["text"][:300] + ("..." if len(s["text"]) > 300 else ""))

if question := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        store = get_store()
        if store.count() == 0:
            answer = "No documents indexed yet — upload and ingest a PDF first."
            sources = []
        else:
            embedder = get_embedder()
            result = retrieve(question, embedder, store, k=k, min_score=min_score)

            if not result.is_confident:
                st.info(
                    f"Low confidence match (top score {result.top_score:.2f} < {min_score}). "
                    "Answering anyway, but treat this with skepticism."
                )

            with st.spinner("Thinking..."):
                answer = generate_answer(question, result.chunks)
            sources = result.chunks

        st.markdown(answer)
        if sources:
            with st.expander("Sources"):
                for s in sources:
                    st.markdown(f"**{s['source']}, p.{s['page']}** (score {s['score']:.2f})")
                    st.caption(s["text"][:300] + ("..." if len(s["text"]) > 300 else ""))

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
