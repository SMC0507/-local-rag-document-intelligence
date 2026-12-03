
def split_pages_into_chunks(
    pages,
    chunk_size=1000,
    chunk_overlap=200
):
    """
    Split extracted PDF pages into smaller text chunks.

    Each chunk retains its source and page number.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be non-negative "
            "and smaller than chunk_size"
        )

    chunks = []
    chunk_id = 0

    for page in pages:

        text = page["text"]
        source = page["source"]
        page_number = page["page"]

        if not text.strip():
            continue

        start = 0

        while start < len(text):

            end = start + chunk_size
            chunk_text = text[start:end]

            chunks.append({
                "chunk_id": chunk_id,
                "source": source,
                "page": page_number,
                "text": chunk_text
            })

            chunk_id += 1

            if end >= len(text):
                break

            start = end - chunk_overlap

    return chunks


if __name__ == "__main__":

    import sys
    from pdf_loader import extract_pdf

    if len(sys.argv) != 2:
        print("Usage: python src/text_splitter.py file.pdf")
        raise SystemExit(1)

    pages = extract_pdf(sys.argv[1])

    chunks = split_pages_into_chunks(pages)

    for chunk in chunks[:5]:
        print(f"\n--- Chunk {chunk['chunk_id']} ---")
        print(f"Source: {chunk['source']}")
        print(f"Page: {chunk['page']}")
        print(chunk["text"][:300])

    print(f"\nTotal chunks created: {len(chunks)}")
