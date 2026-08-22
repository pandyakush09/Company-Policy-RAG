"""
vectorstore.py
--------------
Wraps all Chroma reads/writes. Isolated so swapping vector stores later
(e.g. pgvector, Qdrant on AWS) only touches this one file and ingest.py's
call sites don't need to change shape.
"""

from .config import get_collection


def upsert_chunks(ids: list[str], embeddings: list[list[float]],
                   documents: list[str], metadatas: list[dict]) -> None:
    collection = get_collection()
    collection.upsert(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)


def query_collection(query_embedding: list[float], top_k: int) -> dict:
    collection = get_collection()
    return collection.query(query_embeddings=[query_embedding], n_results=top_k)


def collection_count() -> int:
    return get_collection().count()