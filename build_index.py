
import json
import re
from pathlib import Path

import fitz
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

DOCUMENTS_DIR = Path("data/documents")
INDEX_FILE = "rag_index.faiss"
CHUNKS_FILE = "chunks.json"

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

CHUNK_SIZE = 900
OVERLAP = 150
BATCH_SIZE = 8


def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_documents():
    pages = []

    pdf_files = list(DOCUMENTS_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            "No PDF files found in data/documents/"
        )

    for pdf_path in pdf_files:
        print(f"Reading: {pdf_path.name}")

        with fitz.open(pdf_path) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                text = clean_text(page.get_text("text"))

                if text:
                    pages.append({
                        "text": text,
                        "source": pdf_path.name,
                        "page": page_number
                    })

    return pages


def split_into_chunks(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap value")

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == len(text):
            break

        start = end - overlap

    return chunks


def create_chunks(pages):
    all_chunks = []

    for page in pages:
        page_chunks = split_into_chunks(page["text"])

        for chunk_number, chunk_text in enumerate(page_chunks):
            all_chunks.append({
                "chunk_uid": (
                    f"{page['source']}::"
                    f"{page['page']}::{chunk_number}"
                ),
                "text": chunk_text,
                "source": page["source"],
                "page": page["page"],
                "chunk_id": chunk_number
            })

    return all_chunks


def build_vector_index(chunks):
    model = SentenceTransformer(EMBEDDING_MODEL)

    texts = [item["text"] for item in chunks]

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    ).astype("float32")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    faiss.write_index(index, INDEX_FILE)

    with open(CHUNKS_FILE, "w", encoding="utf-8") as file:
        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\nIndex created successfully!")
    print("Pages:", len(set(
        (item["source"], item["page"]) for item in chunks
    )))
    print("Chunks:", len(chunks))
    print("Vectors:", index.ntotal)


def main():
    pages = extract_documents()

    print("Extracted pages:", len(pages))

    chunks = create_chunks(pages)

    if not chunks:
        raise ValueError("No text chunks were created")

    print("Created chunks:", len(chunks))

    build_vector_index(chunks)


if __name__ == "__main__":
    main()
