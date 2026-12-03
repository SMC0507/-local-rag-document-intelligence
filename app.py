
import sys
from pathlib import Path

import streamlit as st

# Make the src directory available for imports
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

# Application title
st.title("📚 Local RAG Document Intelligence")

st.write(
    "Upload a PDF and ask questions using your "
    "locally hosted AI assistant."
)

# Initialize session state
if "document_ready" not in st.session_state:
    st.session_state.document_ready = False

if "document_name" not in st.session_state:
    st.session_state.document_name = None


# Sidebar
with st.sidebar:

    st.header("Document Upload")

    uploaded_file = st.file_uploader(
        "Upload your PDF",
        type=["pdf"]
    )

    if uploaded_file is not None:

        if st.button("Process Document"):

            try:
                # Save uploaded PDF temporarily
                upload_dir = PROJECT_ROOT / "uploads"
                upload_dir.mkdir(exist_ok=True)

                pdf_path = upload_dir / uploaded_file.name
                pdf_path.write_bytes(uploaded_file.getvalue())

                with st.spinner("Reading PDF..."):

                    pages = extract_pdf(pdf_path)

                with st.spinner("Splitting document into chunks..."):

                    chunks = split_pages_into_chunks(pages)

                with st.spinner("Building vector database..."):

                    build_vector_store(chunks)

                st.session_state.document_ready = True
                st.session_state.document_name = uploaded_file.name

                st.success("Document processed successfully!")

            except Exception as error:

                st.error(f"Processing failed: {error}")


# Main chat area
st.subheader("Ask your document")

if st.session_state.document_ready:

    question = st.text_input(
        "Enter your question",
        placeholder="What is this document about?"
    )

    if st.button("Generate Answer"):

        if question.strip():

            try:

                with st.spinner("Qwen3 is generating your answer..."):

                    answer = generate_answer(question)

                st.markdown("### AI Answer")
                st.write(answer)

            except Exception as error:

                st.error(f"Answer generation failed: {error}")

        else:

            st.warning("Please enter a question.")

else:

    st.info("Upload and process a PDF to begin.")

st.divider()

st.caption(
    "Powered by Python | Ollama | Qwen3 | Nomic Embeddings | FAISS"
)
