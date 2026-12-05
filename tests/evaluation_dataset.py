
EVALUATION_DATASET = [
    {
        "question": "What does a document loader do?",
        "reference_answer": (
            "A document loader reads a file and makes "
            "its contents available to the application."
        ),
        "relevant_pages": [
            {"source": "example.pdf", "page": 2}
        ]
    },
    {
        "question": "What does a document loader do with a PDF?",
        "reference_answer": (
            "For a text-based PDF, a document loader "
            "extracts text page by page."
        ),
        "relevant_pages": [
            {"source": "example.pdf", "page": 2}
        ]
    },
    {
        "question": "Why might a scanned PDF require OCR?",
        "reference_answer": (
            "Scanned PDFs may contain images rather than "
            "selectable text, so OCR is needed to extract text."
        ),
        "relevant_pages": [
            {"source": "example.pdf", "page": 2}
        ]
    },
    {
        "question": "Why should we test a sample PDF first?",
        "reference_answer": (
            "A small known-good PDF helps separate file "
            "problems from code problems and confirms "
            "that the basic PDF-reading path works."
        ),
        "relevant_pages": [
            {"source": "example.pdf", "page": 2}
        ]
    }
]
