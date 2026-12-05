## Screenshots

### Main Application – RAG Question Answering
![RAG Demo](screenshots/rag-demo.png)

### PDF Upload and Document Management
![Document Upload](screenshots/document-upload.png)

# Local RAG Document Intelligence

A privacy-conscious, locally hosted Retrieval-Augmented Generation (RAG) application that allows users to upload PDF documents, ask questions, and receive context-grounded answers with source and page references.

Built using Python, Ollama, Qwen3, Nomic embeddings, FAISS, and Streamlit.

## Key Features

- **PDF Processing:** Extract text from uploaded PDF documents, page by page.
- **Text Chunking:** Split extracted content into manageable overlapping chunks.
- **Local Embeddings:** Generate document embeddings using Nomic Embed Text through Ollama.
- **Vector Search:** Store and retrieve relevant passages using FAISS similarity search.
- **Local LLM:** Generate contextual answers using Qwen3 8B through Ollama.
- **Source References:** Display the source document, page number, and retrieved passage.
- **Document Management:** Upload, replace, and remove the active document.
- **Chat Interface:** Ask follow-up questions and clear conversation history.
- **Evaluation:** Measure retrieval performance and answer quality.
- **Automated Testing:** Test document processing, vector search, and answer generation.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| Ollama | Local model execution |
| Qwen3 8B | Answer generation |
| Nomic Embed Text | Text embeddings |
| FAISS | Vector similarity search |
| Streamlit | User interface |
| NumPy | Numerical operations |
| Requests | Ollama API communication |
| Pytest | Automated testing |
| PyPDF | PDF text extraction |

## Architecture

```text
             USER
               |
               v
        STREAMLIT UI
               |
               v
         PDF UPLOAD
               |
               v
        PDF EXTRACTION
               |
               v
         TEXT CHUNKING
               |
               v
       NOM​​IC EMBEDDINGS
               |
               v
          FAISS INDEX
               |
               |
USER QUESTION   |
      |         |
      v         v
  QUERY EMBEDDING
      |
      v
  FAISS RETRIEVAL
      |
      v
 RELEVANT CONTEXT
      |
      v
     QWEN3 8B
      |
      v
 GROUNDED ANSWER
      |
      v
 ANSWER + SOURCES
```

## How It Works

1. The user uploads a PDF document.
2. The PDF loader extracts text from individual pages.
3. The text splitter divides content into overlapping chunks.
4. Nomic Embed Text converts each chunk into a numerical embedding.
5. FAISS stores the embeddings for efficient similarity search.
6. The user's question is converted into an embedding.
7. FAISS retrieves the most relevant document chunks.
8. Qwen3 receives the retrieved context and generates an answer.
9. The application displays the answer alongside source document and page references.

## Project Structure

```text
local-rag-document-intelligence/
│
├── src/
│   ├── pdf_loader.py
│   ├── text_splitter.py
│   ├── vector_store.py
│   └── rag_pipeline.py
│
├── tests/
│   ├── test_pdf_loader.py
│   ├── test_text_splitter.py
│   ├── test_evaluation.py
│   ├── test_vector_store.py
│   ├── test_rag_pipeline.py
│   └── evaluation_dataset.py
│
├── sample_documents/
├── screenshots/
├── storage/
├── uploads/
│
├── app.py
├── evaluate_retrieval.py
├── test_answer_evaluation.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/SCM0507/local-rag-document-intelligence.git

cd local-rag-document-intelligence
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and configure Ollama

Download Ollama from:

https://ollama.com/

Pull the required models:

```bash
ollama pull qwen3:8b
ollama pull nomic-embed-text
```

Ensure Ollama is running before starting the application.

### 5. Launch the application

```bash
streamlit run app.py
```

## Evaluation Results

The project includes retrieval and answer-quality evaluation.

### Retrieval Performance

| Metric | Result |
|---|---:|
| Average Precision@3 | 0.500 |
| Average Recall@3 | 1.000 |
| Mean Reciprocal Rank | 1.000 |

### Answer Quality

| Metric | Result |
|---|---:|
| Average Faithfulness | 5.00/5 |
| Average Answer Relevance | 5.00/5 |

These are results from the current evaluation dataset. Answer-quality scores are generated using an LLM-as-a-judge approach.

## Automated Testing

The project includes automated tests using Pytest.

Current test coverage includes:

- PDF loader validation
- Text chunking and overlap
- Retrieval evaluation metrics
- FAISS vector database creation
- Semantic search
- Vector database deletion
- RAG answer generation
- Source metadata validation
- API error handling

Run the complete test suite:

```bash
python -m pytest -v
```

**Current result: 23 tests passed.**

## Privacy and Local Execution

The application uses locally hosted Ollama models for embedding generation and answer generation. Document processing and vector retrieval are performed locally.

No external LLM API key is required.

## Future Improvements

- Support multiple documents simultaneously.
- Add OCR for scanned PDFs.
- Improve retrieval using hybrid search.
- Implement reranking for better retrieval precision.
- Add conversation memory.
- Improve evaluation with larger, independently verified datasets.
- Add Docker deployment.

## Author

**Shaurya Chowdhary**

GitHub: https://github.com/SMC0507

---

*Developed as a hands-on AI/GenAI engineering portfolio project.*
