"""Lite-PDF-Reader — Streamlit UI. Run: streamlit run app.py"""
from __future__ import annotations

from dataclasses import replace

import streamlit as st

from lite_pdf_reader.config import DEFAULT_EMBED_MODELS, Settings
from lite_pdf_reader.embed import get_embedder
from lite_pdf_reader.pipeline import Document, EmptyDocumentError, get_or_build_index, index_key
from lite_pdf_reader.rag import stream_answer
from lite_pdf_reader.store import Hit

st.set_page_config(page_title="Lite-PDF-Reader", page_icon="📄", layout="wide")


def render_sources(hits: list[Hit]) -> None:
    if not hits:
        return
    with st.expander(f"Sources ({len(hits)} excerpts)"):
        for hit in hits:
            st.markdown(f"**{hit.chunk.source} — page {hit.chunk.page}** · score `{hit.score:.3f}`")
            st.caption(hit.chunk.text[:900] + ("..." if len(hit.chunk.text) > 900 else ""))
            st.divider()


def sidebar() -> tuple[Settings, list[Document]]:
    base = Settings.from_env()
    with st.sidebar:
        st.title("📄 Lite-PDF-Reader")
        st.caption("Talk to your papers — with page-level citations.")

        uploads = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)

        with st.expander("Settings", expanded=not base.api_key):
            api_key = st.text_input("API key", value=base.api_key, type="password")
            base_url = st.text_input("Base URL", value=base.base_url)
            chat_model = st.text_input("Chat model", value=base.chat_model)
            backend = st.selectbox(
                "Embeddings", ["api", "local"], index=0 if base.embed_backend == "api" else 1
            )
            top_k = st.slider("Excerpts retrieved (top-k)", 1, 12, base.top_k)

        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.markdown("---")
        st.caption("Tip: use 'local' embeddings for a free, offline setup.")

    # Switching backend must also switch the default model, or the loader will fail.
    embed_model = (
        base.embed_model if backend == base.embed_backend else DEFAULT_EMBED_MODELS[backend]
    )
    settings = replace(
        base,
        api_key=api_key,
        base_url=base_url,
        chat_model=chat_model,
        embed_backend=backend,
        embed_model=embed_model,
        embed_api_key=api_key or base.embed_api_key,
        top_k=top_k,
    )
    docs = [Document(name=f.name, data=f.getvalue()) for f in uploads or []]
    return settings, docs


settings, docs = sidebar()

st.title("📄 Lite-PDF-Reader")
st.caption("Upload a PDF, ask anything — every answer cites the exact page.")

if not docs:
    st.info("Upload one or more PDFs from the sidebar to begin.")
    st.stop()

if not settings.api_key:
    st.error("Add an API key in the sidebar (for Ollama any non-empty string works, e.g. 'ollama').")
    st.stop()

key = index_key(docs, settings)
try:
    with st.spinner("Reading and indexing your PDFs..."):
        store = get_or_build_index(docs, settings)
except EmptyDocumentError as exc:
    st.error(str(exc))
    st.stop()
except Exception as exc:
    st.error(f"Indexing failed: {exc}")
    st.stop()

if st.session_state.get("index_key") != key:
    st.session_state.index_key = key
    st.session_state.messages = []

st.success(f"Indexed **{len(store)} chunks** from {len(docs)} file(s).", icon="✅")

for message in st.session_state.get("messages", []):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("hits"):
            render_sources(message["hits"])

if prompt := st.chat_input("Ask something about your PDFs..."):
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            embedder = get_embedder(settings)
            hits = store.search(embedder.encode([prompt])[0], settings.top_k)
            answer = st.write_stream(stream_answer(prompt, hits, settings, history))
            render_sources(hits)
        except Exception as exc:
            st.error(f"Something went wrong: {exc}")
            st.stop()

    st.session_state.messages.append({"role": "assistant", "content": answer, "hits": hits})