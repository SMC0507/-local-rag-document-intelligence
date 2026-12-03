
import pytest

from src.pdf_loader import extract_pdf


def test_missing_pdf_raises_error(tmp_path):

    missing_file = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):
        extract_pdf(missing_file)


def test_non_pdf_file_raises_error(tmp_path):

    text_file = tmp_path / "document.txt"
    text_file.write_text("Hello world")

    with pytest.raises(ValueError):
        extract_pdf(text_file)
