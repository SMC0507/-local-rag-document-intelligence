
import json
from pathlib import Path

import faiss
import numpy as np
import requests

from pdf_loader import extract_pdf
from text_splitter import split_pages_into_chunks


# Ollama embedding API
OLLAMA_URL = "http://localhost:11434/api/embeddings"
MODEL_NAME = "nomic-embed-text"

# Where the vector database will be stored
STORAGE_DIR = Path("storage")
INDEX_PATH = STORAGE_DIR / "faiss.index"
METADATA_PATH = STORAGE_DIR / "chunks.json"


def create_embedding(text):
    """Convert text into a numerical vector using Ollama."""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": "search_document: " + text
        },
        timeout=120
    )

    response.raise_for_status()

    embedding = response.json()["embedding"]

    return np.array(embedding, dtype="float32")


def build_vector_store(chunks):
    """Create and save a FAISS vector database."""

    if not chunks:
        raise ValueError("No text chunks were provided.")

    embeddings = []

    print("Generating embeddings...")

    for i, chunk in enumerate(chunks):

        vector = create_embedding(chunk["text"])
        embeddings.append(vector)

        print(f"Processed chunk {i + 1}/{len(chunks)}")

    # Convert embeddings into a NumPy matrix
    embedding_matrix = np.vstack(embeddings)

    # Normalize vectors for cosine similarity
    faiss.normalize_L2(embedding_matrix)

    # Create FAISS index
    dimension = embedding_matrix.shape[1]
    index = faiss.IndexFlatIP(dimension)

    # Add vectors to the index
    index.add(embedding_matrix)

    # Create storage directory
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)

    # Save FAISS index
    faiss.write_index(index, str(INDEX_PATH))

    # Save original text and metadata
    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False, indent=2)

    print("\nVector database created successfully!")
    print("Total vectors:", index.ntotal)
    print("Vector dimensions:", dimension)


def search_vector_store(question, top_k=3):
    """Find the most relevant chunks for a question."""

    if not INDEX_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError("Vector database not found. Build it first.")

    index = faiss.read_index(str(INDEX_PATH))

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    # Create an embedding for the user's question
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": "search_query: " + question
        },
        timeout=120
    )

    response.raise_for_status()

    query_vector = np.array(
        [response.json()["embedding"]],
        dtype="float32"
    )

    faiss.normalize_L2(query_vector)

    # Search for the closest vectors
    scores, indices = index.search(
        query_vector,
        min(top_k, index.ntotal)
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        result = chunks[int(idx)].copy()
        result["similarity_score"] = float(score)

        results.append(result)

    return results


if __name__ == "__main__":

    import sys

    if len(sys.argv) != 2:
        print("Usage: python src/vector_store.py file.pdf")
        raise SystemExit(1)

    pdf_path = sys.argv[1]

    # Step 1: Extract PDF text
    pages = extract_pdf(pdf_path)

    # Step 2: Split text into chunks
    chunks = split_pages_into_chunks(pages)

    print("Total chunks:", len(chunks))

    # Step 3: Generate embeddings and build FAISS
    build_vector_store(chunks)

    # Step 4: Test semantic search
    question = input("\nEnter a question about your PDF: ")

    results = search_vector_store(question)

    print("\nMost relevant passages:")

    for result in results:
        print("\n----------------------------")
        print("Source:", result["source"])
        print("Page:", result["page"])
        print("Similarity:", round(result["similarity_score"], 4))
        print(result["text"][:500])
