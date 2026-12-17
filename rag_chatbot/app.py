"""Streamlit chat UI.

Run:  streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from rag.memory import ConversationMemory
from rag.pipeline import RAGPipeline
from settings import settings

st.set_page_config(page_title="EasyGov RAG", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Loading models and vector store...")
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


def render_sources(chunks) -> None:
    if not chunks:
        return
    with st.expander(f"Sources ({len(chunks)})"):
        for i, c in enumerate(chunks, start=1):
            loc = f"{c.source}, p.{c.page}" if c.page else c.source
            st.markdown(f"**[{i}] {loc}**  ·  relevance {c.score:.2f}")
            st.caption(c.text[:400] + ("..." if len(c.text) > 400 else ""))


try:
    settings.validate()
except Exception as exc:
    st.error(str(exc))
    st.stop()

pipeline = get_pipeline()

if "memory" not in st.session_state:
    st.session_state.memory = ConversationMemory(settings.memory_max_turns)
    st.session_state.messages = []  # [{"role", "content", "sources"}]

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Knowledge base")
    st.caption(f"{pipeline.store.count()} chunks indexed")
    for name, n in pipeline.store.sources().items():
        st.write(f"📄 {name} ({n})")

    uploads = st.file_uploader(
        "Add documents",
        type=[e.lstrip(".") for e in settings.supported_extensions],
        accept_multiple_files=True,
    )
    if st.button("Index uploaded files", disabled=not uploads, use_container_width=True):
        settings.docs_dir.mkdir(parents=True, exist_ok=True)
        with st.spinner("Indexing..."):
            for up in uploads:
                target = settings.docs_dir / up.name
                target.write_bytes(up.getbuffer())
                pipeline.ingest_file(target)
        st.rerun()

    if st.button("Re-index docs folder", use_container_width=True):
        with st.spinner("Indexing..."):
            pipeline.ingest_directory()
        st.rerun()

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.memory.clear()
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption(
        f"Model: {settings.llm_model}  \nTop-K: {settings.top_k}  ·  "
        f"Reranker: {'on' if settings.use_reranker else 'off'}"
    )

# ------------------------------------------------------------------- chat
st.title("📚 EasyGov RAG")
st.caption("Government and educational document assistant")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_sources(msg.get("sources"))

if question := st.chat_input("Ask a question about your documents"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            chunks, tokens = pipeline.ask_stream(question, st.session_state.memory)
            answer = st.write_stream(tokens)
            render_sources(chunks)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": chunks}
            )
        except Exception as exc:
            st.error(f"Something went wrong: {exc}")
