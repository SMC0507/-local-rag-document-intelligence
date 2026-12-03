
import sys
from pathlib import Path

import streamlit as st

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pdf_loader import extract_pdf
from text_splitter import split_pages_into_chunks
from vector_store import build_vector_store
from rag_pipeline import generate_answer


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


# Sidebar
with st.sidebar:
    st.header("Document Management")

    uploaded_file = st.file_uploader(
        "Upload your PDF",
        type=["pdf"]
    )

    if uploaded_file is not None:
        if st.button("Process Document"):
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

                st.success("Document processed successfully!")

            except Exception as error:
                st.error(f"Processing failed: {error}")

    if st.session_state.document_ready:
        st.success(
            f"Active document: {st.session_state.document_name}"
        )

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()


# Main chat area
st.subheader("Chat with your document")

if st.session_state.document_ready:

    # Display previous messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    question = st.chat_input(
        "Ask something about your PDF..."
    )

    if question:
        # Save and display user question
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        # Generate AI answer
        with st.chat_message("assistant"):
            with st.spinner("Qwen3 is thinking..."):
                try:
                    answer = generate_answer(question)
                    st.markdown(answer)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as error:
                    st.error(f"Answer generation failed: {error}")

else:
    st.info("Upload and process a PDF to start chatting.")


st.divider()

st.caption(
    "Python | Streamlit | Ollama | Qwen3 | Nomic | FAISS"
)
