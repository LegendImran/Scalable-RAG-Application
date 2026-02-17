"""Streamlit frontend for the scalable RAG application."""

from __future__ import annotations

import uuid

from dotenv import load_dotenv
import streamlit as st

from src.core.settings import Settings
from src.pipeline.rag_pipeline import RAGPipeline


@st.cache_resource(show_spinner=False)
def build_pipeline(settings: Settings) -> RAGPipeline:
    """Create and cache the RAG pipeline for the Streamlit process."""
    return RAGPipeline(settings)


def initialize_session_state() -> None:
    """Ensure required Streamlit session state keys exist."""
    if "namespace" not in st.session_state:
        st.session_state.namespace = _new_namespace()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "indexed_files" not in st.session_state:
        st.session_state.indexed_files = []


def _new_namespace() -> str:
    """Generate an isolated namespace for per-session document storage."""
    return f"session-{uuid.uuid4().hex[:12]}"


def render_sidebar(pipeline: RAGPipeline, settings: Settings) -> None:
    """Render sidebar controls for upload, indexing, and session management."""
    st.sidebar.header("Knowledge Base")
    st.sidebar.caption(f"Namespace: `{st.session_state.namespace}`")

    uploaded_files = st.sidebar.file_uploader(
        "Upload one or more files",
        type=["pdf", "txt", "md", "docx"],
        accept_multiple_files=True,
    )

    if st.sidebar.button("Index Uploaded Files", use_container_width=True):
        if not uploaded_files:
            st.sidebar.warning("Please upload at least one file before indexing.")
        else:
            try:
                with st.spinner("Indexing files into Pinecone..."):
                    result = pipeline.ingest_uploaded_files(
                        uploaded_files,
                        st.session_state.namespace,
                    )

                st.session_state.indexed_files = [file.name for file in uploaded_files]
                st.sidebar.success(
                    f"Indexed {result.total_chunks} chunks from {result.total_files} file(s)."
                )
            except Exception as error:
                st.sidebar.error(f"Indexing failed: {error}")

    if st.sidebar.button("Start New Namespace", use_container_width=True):
        st.session_state.namespace = _new_namespace()
        st.session_state.messages = []
        st.session_state.indexed_files = []
        st.sidebar.success("Created a new namespace and cleared chat history.")

    st.sidebar.divider()
    st.sidebar.subheader("Runtime Config")
    st.sidebar.write(f"Index: `{settings.pinecone_index_name}`")
    st.sidebar.write(f"Embedding: `{settings.embedding_model}`")
    st.sidebar.write(f"Chat model: `{settings.llm_model}`")

    if st.session_state.indexed_files:
        st.sidebar.divider()
        st.sidebar.subheader("Indexed Files")
        for name in st.session_state.indexed_files:
            st.sidebar.write(f"- {name}")


def render_chat(pipeline: RAGPipeline) -> None:
    """Render chat history and handle new question submissions."""
    st.title("Scalable RAG Assistant")
    st.write(
        "Upload documents, ask questions, and automatically fallback to internet search "
        "when your files do not contain the answer."
    )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                st.caption(f"Source: {message.get('source', 'unknown')}")
                citations = message.get("citations", [])
                if citations:
                    st.write("References:")
                    for citation in citations:
                        st.write(f"- {citation}")

    question = st.chat_input("Ask a question about your uploaded files...")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Generating answer..."):
                result = pipeline.ask(question, st.session_state.namespace)

            st.markdown(result.answer)
            st.caption(f"Source: {result.source}")
            if result.citations:
                st.write("References:")
                for citation in result.citations:
                    st.write(f"- {citation}")

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result.answer,
                    "source": result.source,
                    "citations": result.citations,
                }
            )
        except Exception as error:
            st.error(f"Failed to generate answer: {error}")


def main() -> None:
    """Application entrypoint."""
    st.set_page_config(page_title="RAG with Internet Fallback", layout="wide")
    load_dotenv()

    try:
        settings = Settings.from_env()
    except ValueError as error:
        st.error(str(error))
        st.stop()

    initialize_session_state()

    try:
        pipeline = build_pipeline(settings)
    except Exception as error:  # pragma: no cover - runtime bootstrap failures
        st.error(f"Failed to initialize RAG pipeline: {error}")
        st.stop()

    render_sidebar(pipeline, settings)
    render_chat(pipeline)


if __name__ == "__main__":
    main()
