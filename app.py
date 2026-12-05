
import sys
from pathlib import Path

import streamlit as st

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pdf_loader import extract_pdf
from text_splitter import split_pages_into_chunks
from vector_store import (
    build_vector_store,
    delete_vector_store,
    vector_store_exists,
)
from rag_pipeline import generate_answer_with_sources


# Page configuration
st.set_page_config(
    page_title="Local RAG Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Local RAG Document Intelligence")
st.caption("Ask questions about your documents using local AI.")


# Initialize session state
if "document_ready" not in st.session_state:
    st.session_state.document_ready = False

if "document_name" not in st.session_state:
    st.session_state.document_name = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "confirm_remove" not in st.session_state:
    st.session_state.confirm_remove = False


# Function to display retrieved sources
def display_sources(sources):

    with st.expander("📚 Sources Used"):

        if sources:

            for index, source in enumerate(sources, start=1):

                st.markdown(
                    f"**Source {index}: {source['source']}**"
                )

                st.write(f"Page: {source['page']}")
                st.caption(source["text"])

                score = source.get(
                    "similarity_score",
                    source.get("score")
                )

                if score is not None:
                    st.caption(
                        f"Similarity score: {score:.4f}"
                    )

                st.divider()

        else:
            st.info("No supporting sources were retrieved.")


# Sidebar
with st.sidebar:

    st.header("Document Management")

    uploaded_file = st.file_uploader(
        "Upload your PDF",
        type=["pdf"]
    )

    if uploaded_file is not None:

        if st.button("Process / Replace Document"):

            try:

                upload_dir = PROJECT_ROOT / "uploads"
                upload_dir.mkdir(exist_ok=True)

                pdf_path = upload_dir / uploaded_file.name
                pdf_path.write_bytes(uploaded_file.getvalue())

                with st.spinner("Reading PDF..."):
                    pages = extract_pdf(pdf_path)

                with st.spinner("Creating chunks..."):
                    chunks = split_pages_into_chunks(pages)

                if not chunks:
                    raise ValueError(
                        "No readable text was found in this PDF."
                    )

                with st.spinner("Building vector database..."):
                    build_vector_store(chunks)

                st.session_state.document_ready = True
                st.session_state.document_name = uploaded_file.name
                st.session_state.messages = []
                st.session_state.confirm_remove = False

                st.success("Document processed successfully!")

                st.rerun()

            except Exception as error:

                st.error(f"Processing failed: {error}")

    # Active document information
    if st.session_state.document_ready:

        st.success(
            f"Active document: {st.session_state.document_name}"
        )

    else:
        st.info("No active document.")

    st.divider()

    # Clear chat
    if st.button("Clear Chat", use_container_width=True):

        st.session_state.messages = []
        st.rerun()

    # Remove document
    if st.session_state.document_ready:

        if st.button(
            "Remove Document",
            type="secondary",
            use_container_width=True
        ):

            st.session_state.confirm_remove = True

        if st.session_state.confirm_remove:

            st.warning(
                "Are you sure you want to remove the active document?"
            )

            col1, col2 = st.columns(2)

            with col1:

                if st.button("Yes, Remove"):

                    try:

                        delete_vector_store()

                        st.session_state.document_ready = False
                        st.session_state.document_name = None
                        st.session_state.messages = []
                        st.session_state.confirm_remove = False

                        st.success("Document removed successfully!")

                        st.rerun()

                    except Exception as error:

                        st.error(
                            f"Could not remove document: {error}"
                        )

            with col2:

                if st.button("Cancel"):

                    st.session_state.confirm_remove = False
                    st.rerun()


# Main chat area
st.subheader("Chat with your document")

# Verify that session state and disk storage agree
if st.session_state.document_ready and not vector_store_exists():

    st.session_state.document_ready = False
    st.session_state.document_name = None
    st.session_state.messages = []

    st.warning(
        "The document database is missing. Please upload and process your PDF again."
    )


if st.session_state.document_ready:

    # Display chat history
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant":
                display_sources(message.get("sources", []))

    # Chat input
    question = st.chat_input(
        "Ask something about your PDF..."
    )

    if question:

        # Save user question
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        # Generate answer and retrieve sources
        with st.chat_message("assistant"):

            with st.spinner("Qwen3 is thinking..."):

                try:

                    result = generate_answer_with_sources(question)

                    answer = result["answer"]
                    sources = result["sources"]

                    st.markdown(answer)

                    display_sources(sources)

                    # Save answer and sources
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                except Exception as error:

                    st.error(
                        f"Answer generation failed: {error}"
                    )

else:

    st.info("Upload and process a PDF to start chatting.")


st.divider()

st.caption(
    "Python | Streamlit | Ollama | Qwen3 | Nomic | FAISS"
)
