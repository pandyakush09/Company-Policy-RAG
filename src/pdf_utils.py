"""
pdf_utils.py
------------
Pure text-processing functions: load a PDF's pages, chunk text into
overlapping windows. No I/O to embeddings or the vector store here --
keeps this module trivially unit-testable in isolation.
"""

from pathlib import Path

from pypdf import PdfReader

from .config import CHUNK_OVERLAP, CHUNK_SIZE


def load_pdf_pages(pdf_path: Path) -> list[dict]:
    """Returns a list of {text, page} dicts, one per non-empty page."""
    reader = PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"text": text, "page": i + 1})
    return pages


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Simple character-based sliding-window chunker."""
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