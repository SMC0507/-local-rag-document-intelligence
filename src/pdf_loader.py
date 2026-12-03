
from pathlib import Path
from pypdf import PdfReader


def extract_pdf(pdf_path):
    """
    Extract text from every page of a PDF.

    Returns a list containing page text
    and page metadata.
    """

    pdf_path = Path(pdf_path)

    # Check whether the file exists
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    # Check whether it is a PDF
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported")

    # Read the PDF
    reader = PdfReader(str(pdf_path))

    extracted_pages = []

    # Extract text page by page
    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        extracted_pages.append({
            "page": page_number,
            "source": pdf_path.name,
            "text": text.strip()
        })

    return extracted_pages


if __name__ == "__main__":

    import sys

    if len(sys.argv) != 2:
        print("Usage: python src/pdf_loader.py file.pdf")
        raise SystemExit(1)

    pages = extract_pdf(sys.argv[1])

    for page in pages:
        print(f"\n--- Page {page['page']} ---")
        print(page["text"][:1000])

    print(f"\nTotal pages extracted: {len(pages)}")
