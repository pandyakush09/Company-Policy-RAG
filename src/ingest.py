"""
ingest.py
---------
Loads all PDFs from Policy_Files/, chunks them, embeds each chunk,
and upserts them into the shared Chroma collection.

Run:
    python src/ingest.py
"""

import hashlib
from pathlib import Path

from .config import POLICY_DIR
from .embeddings import embed_texts
from .pdf_utils import chunk_text, load_pdf_pages
from .vectorstore import collection_count, upsert_chunks

BATCH_SIZE = 100  # stay comfortably under embedding API batch limits


def ingest_pdf(pdf_path: Path) -> int:
    print(f"Processing {pdf_path.name}...")
    pages = load_pdf_pages(pdf_path)

    all_chunks, all_metadatas, all_ids = [], [], []

    for page in pages:
        for chunk_idx, chunk in enumerate(chunk_text(page["text"])):
            # Prepend doc title so retrieval has document-level context
            # even after the chunk is embedded in isolation.
            chunk_with_context = f"[Document: {pdf_path.stem}]\n{chunk}"
            chunk_id = hashlib.md5(
                f"{pdf_path.name}-p{page['page']}-c{chunk_idx}".encode()
            ).hexdigest()

            all_chunks.append(chunk_with_context)
            all_metadatas.append({"source": pdf_path.name, "page": page["page"]})
            all_ids.append(chunk_id)

    if not all_chunks:
        print(f"  No text extracted from {pdf_path.name}, skipping.")
        return 0

    for i in range(0, len(all_chunks), BATCH_SIZE):
        batch_texts = all_chunks[i:i + BATCH_SIZE]
        batch_ids = all_ids[i:i + BATCH_SIZE]
        batch_meta = all_metadatas[i:i + BATCH_SIZE]
        embeddings = embed_texts(batch_texts)
        upsert_chunks(batch_ids, embeddings, batch_texts, batch_meta)

    print(f"  Ingested {len(all_chunks)} chunks from {pdf_path.name}")
    return len(all_chunks)


def main():
    if not POLICY_DIR.exists():
        raise FileNotFoundError(f"Policy_Files directory not found at {POLICY_DIR}")

    pdf_files = sorted(POLICY_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDFs found in {POLICY_DIR}")
        return

    for pdf_path in pdf_files:
        ingest_pdf(pdf_path)

    print(f"\nDone. Collection now has {collection_count()} chunks total.")


if __name__ == "__main__":
    main()