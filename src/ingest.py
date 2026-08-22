"""
ingest.py
---------
Loads all PDFs from Policy_Files/, chunks them, embeds each chunk,
and stores them in a local persistent Chroma collection.

Run:
    python src/ingest.py
"""

import os
import hashlib
from pathlib import Path

from pypdf import PdfReader
from openai import OpenAI
import chromadb
from dotenv import load_dotenv

load_dotenv()

# ---- Config ----------------------------------------------------------
POLICY_DIR = Path(__file__).resolve().parent.parent / "Policy_Files"
CHROMA_DIR = Path(__file__).resolve().parent.parent / "chroma_db"
COLLECTION_NAME = "company_policies"
EMBED_MODEL = "text-embedding-3-small"
CHUNK_SIZE = 800      # characters, not tokens (simple + good enough to start)
CHUNK_OVERLAP = 150

client = OpenAI()  # reads OPENAI_API_KEY from env
chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))


# ---- Step 1: Load + extract text --------------------------------------
def load_pdf_text(pdf_path: Path) -> list[dict]:
    """Returns a list of {text, page} dicts, one per page."""
    reader = PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            pages.append({"text": text, "page": i + 1})
    return pages


# ---- Step 2: Chunk text -------------------------------------------------
def chunk_text(text: str, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP) -> list[str]:
    """Simple character-based sliding window chunker."""
    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


# ---- Step 3: Embed -------------------------------------------------------
def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch-embed a list of strings via OpenAI."""
    response = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [item.embedding for item in response.data]


# ---- Step 4: Ingest one PDF ----------------------------------------------
def ingest_pdf(pdf_path: Path, collection):
    print(f"Processing {pdf_path.name}...")
    pages = load_pdf_text(pdf_path)

    all_chunks = []
    all_metadatas = []
    all_ids = []

    for page in pages:
        page_chunks = chunk_text(page["text"])
        for chunk_idx, chunk in enumerate(page_chunks):
            # Prepend doc title so retrieval has document-level context
            # even after the chunk is embedded in isolation.
            chunk_with_context = f"[Document: {pdf_path.stem}]\n{chunk}"

            chunk_id_raw = f"{pdf_path.name}-p{page['page']}-c{chunk_idx}"
            chunk_id = hashlib.md5(chunk_id_raw.encode()).hexdigest()

            all_chunks.append(chunk_with_context)
            all_metadatas.append({
                "source": pdf_path.name,
                "page": page["page"],
            })
            all_ids.append(chunk_id)

    if not all_chunks:
        print(f"  No text extracted from {pdf_path.name}, skipping.")
        return

    # Embed in batches of 100 to stay well under API limits
    batch_size = 100
    for i in range(0, len(all_chunks), batch_size):
        batch_texts = all_chunks[i:i + batch_size]
        batch_ids = all_ids[i:i + batch_size]
        batch_meta = all_metadatas[i:i + batch_size]

        embeddings = embed_texts(batch_texts)

        collection.upsert(
            ids=batch_ids,
            embeddings=embeddings,
            documents=batch_texts,
            metadatas=batch_meta,
        )

    print(f"  Ingested {len(all_chunks)} chunks from {pdf_path.name}")


# ---- Main -----------------------------------------------------------------
def main():
    if not POLICY_DIR.exists():
        raise FileNotFoundError(f"Policy_Files directory not found at {POLICY_DIR}")

    collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)

    pdf_files = sorted(POLICY_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDFs found in {POLICY_DIR}")
        return

    for pdf_path in pdf_files:
        ingest_pdf(pdf_path, collection)

    print(f"\nDone. Collection '{COLLECTION_NAME}' now has {collection.count()} chunks total.")


if __name__ == "__main__":
    main()