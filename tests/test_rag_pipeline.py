
import sys
from pathlib import Path

import pytest

# Make src modules importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import rag_pipeline


@pytest.fixture
def sample_chunks():
    return [
        {
            "source": "sample.pdf",
            "page": 1,
            "text": "A document loader extracts text from PDF files.",
            "similarity_score": 0.95
        },
        {
            "source": "sample.pdf",
            "page": 2,
            "text": "OCR extracts text from scanned documents.",
            "similarity_score": 0.85
        }
    ]


def test_generate_answer_with_sources(
    monkeypatch, sample_chunks
):

    # Mock FAISS retrieval
    monkeypatch.setattr(
        rag_pipeline,
        "search_vector_store",
        lambda question, top_k: sample_chunks
    )

    # Mock Qwen3 response
    class MockResponse:

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "message": {
                    "content": "A document loader extracts text from PDF files."
                }
            }

    monkeypatch.setattr(
        rag_pipeline.requests,
        "post",
        lambda *args, **kwargs: MockResponse()
    )

    result = rag_pipeline.generate_answer_with_sources(
        "What does a document loader do?"
    )

    assert result["answer"] == (
        "A document loader extracts text from PDF files."
    )

    assert len(result["sources"]) == 2
    assert result["sources"][0]["source"] == "sample.pdf"
    assert result["sources"][0]["page"] == 1
    assert result["sources"][0]["similarity_score"] == 0.95


def test_no_retrieved_chunks_returns_empty_sources(monkeypatch):

    monkeypatch.setattr(
        rag_pipeline,
        "search_vector_store",
        lambda question, top_k: []
    )

    result = rag_pipeline.generate_answer_with_sources(
        "Unknown question"
    )

    assert result["answer"] == (
        "No relevant information was found."
    )

    assert result["sources"] == []


def test_generate_answer_returns_string(
    monkeypatch, sample_chunks
):

    monkeypatch.setattr(
        rag_pipeline,
        "search_vector_store",
        lambda question, top_k: sample_chunks
    )

    class MockResponse:

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "message": {
                    "content": "This is a test answer."
                }
            }

    monkeypatch.setattr(
        rag_pipeline.requests,
        "post",
        lambda *args, **kwargs: MockResponse()
    )

    answer = rag_pipeline.generate_answer(
        "What does a document loader do?"
    )

    assert isinstance(answer, str)
    assert answer == "This is a test answer."


def test_prompt_contains_question_and_context(
    monkeypatch, sample_chunks
):

    captured_request = {}

    monkeypatch.setattr(
        rag_pipeline,
        "search_vector_store",
        lambda question, top_k: sample_chunks
    )

    class MockResponse:

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "message": {
                    "content": "Test answer."
                }
            }

    def mock_post(url, json, timeout):

        captured_request.update(json)

        return MockResponse()

    monkeypatch.setattr(
        rag_pipeline.requests,
        "post",
        mock_post
    )

    rag_pipeline.generate_answer_with_sources(
        "What does a document loader do?"
    )

    prompt = captured_request["messages"][0]["content"]

    assert "What does a document loader do?" in prompt
    assert "A document loader extracts text from PDF files." in prompt
    assert "sample.pdf" in prompt


def test_api_error_is_propagated(
    monkeypatch, sample_chunks
):

    monkeypatch.setattr(
        rag_pipeline,
        "search_vector_store",
        lambda question, top_k: sample_chunks
    )

    class MockResponse:

        def raise_for_status(self):
            raise requests_error

    requests_error = RuntimeError("Ollama connection failed")

    monkeypatch.setattr(
        rag_pipeline.requests,
        "post",
        lambda *args, **kwargs: MockResponse()
    )

    with pytest.raises(RuntimeError, match="Ollama connection failed"):

        rag_pipeline.generate_answer_with_sources(
            "What does a document loader do?"
        )

