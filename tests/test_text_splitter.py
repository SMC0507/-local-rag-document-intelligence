
import pytest

from src.text_splitter import split_pages_into_chunks


def test_text_is_split_into_chunks():

    pages = [
        {
            "page": 1,
            "source": "sample.pdf",
            "text": "A" * 2500
        }
    ]

    chunks = split_pages_into_chunks(
        pages,
        chunk_size=1000,
        chunk_overlap=200
    )

    assert len(chunks) == 3
    assert chunks[0]["page"] == 1
    assert chunks[0]["source"] == "sample.pdf"
    assert len(chunks[0]["text"]) == 1000
    assert chunks[1]["text"][:200] == chunks[0]["text"][-200:]


def test_empty_pages_produce_no_chunks():

    pages = [
        {
            "page": 1,
            "source": "empty.pdf",
            "text": ""
        }
    ]

    chunks = split_pages_into_chunks(pages)

    assert chunks == []


def test_invalid_chunk_size_raises_error():

    with pytest.raises(ValueError):
        split_pages_into_chunks([], chunk_size=0)


def test_invalid_overlap_raises_error():

    with pytest.raises(ValueError):
        split_pages_into_chunks(
            [],
            chunk_size=100,
            chunk_overlap=100
        )
