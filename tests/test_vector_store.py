
import sys
from pathlib import Path

import faiss
import numpy as np
import pytest

# Make src modules importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import vector_store


@pytest.fixture
def temporary_storage(tmp_path, monkeypatch):

    monkeypatch.setattr(
        vector_store,
        "STORAGE_DIR",
        tmp_path
    )

    monkeypatch.setattr(
        vector_store,
        "INDEX_PATH",
        tmp_path / "faiss.index"
    )

    monkeypatch.setattr(
        vector_store,
        "METADATA_PATH",
        tmp_path / "chunks.json"
    )

    return tmp_path


def test_vector_store_does_not_exist_initially(temporary_storage):

    assert vector_store.vector_store_exists() is False


def test_build_vector_store(temporary_storage, monkeypatch):

    chunks = [
        {
            "source": "sample.pdf",
            "page": 1,
            "text": "Document loader extracts PDF text."
        },
        {
            "source": "sample.pdf",
            "page": 2,
            "text": "OCR extracts text from scanned PDFs."
        }
    ]

    # Simulate embeddings without calling Ollama
    embeddings = [
        np.array([1.0, 0.0, 0.0], dtype="float32"),
        np.array([0.0, 1.0, 0.0], dtype="float32")
    ]

    monkeypatch.setattr(
        vector_store,
        "create_embedding",
        lambda text: embeddings[
            0 if "Document loader" in text else 1
        ]
    )

    vector_store.build_vector_store(chunks)

    assert vector_store.vector_store_exists() is True

    index = faiss.read_index(
        str(vector_store.INDEX_PATH)
    )

    assert index.ntotal == 2


def test_search_vector_store(temporary_storage, monkeypatch):

    chunks = [
        {
            "source": "sample.pdf",
            "page": 1,
            "text": "Document loader extracts PDF text."
        },
        {
            "source": "sample.pdf",
            "page": 2,
            "text": "OCR extracts text from scanned PDFs."
        }
    ]

    embeddings = [
        np.array([1.0, 0.0, 0.0], dtype="float32"),
        np.array([0.0, 1.0, 0.0], dtype="float32")
    ]

    monkeypatch.setattr(
        vector_store,
        "create_embedding",
        lambda text: embeddings[
            0 if "Document loader" in text else 1
        ]
    )

    vector_store.build_vector_store(chunks)

    class MockResponse:

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "embedding": [1.0, 0.0, 0.0]
            }

    monkeypatch.setattr(
        vector_store.requests,
        "post",
        lambda *args, **kwargs: MockResponse()
    )

    results = vector_store.search_vector_store(
        "What does a document loader do?",
        top_k=2
    )

    assert len(results) == 2
    assert results[0]["page"] == 1
    assert results[0]["similarity_score"] == pytest.approx(1.0)


def test_search_without_vector_store_raises_error(temporary_storage):

    with pytest.raises(FileNotFoundError):

        vector_store.search_vector_store("Test question")


def test_empty_chunks_raise_error():

    with pytest.raises(ValueError):

        vector_store.build_vector_store([])


def test_empty_question_raises_error(temporary_storage):

    with pytest.raises(FileNotFoundError):
        vector_store.search_vector_store("")


def test_delete_vector_store(temporary_storage, monkeypatch):

    vector_store.INDEX_PATH.write_bytes(b"test")
    vector_store.METADATA_PATH.write_text("[]")

    assert vector_store.vector_store_exists() is True

    vector_store.delete_vector_store()

    assert vector_store.vector_store_exists() is False
