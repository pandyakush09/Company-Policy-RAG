"""
embeddings.py
-------------
Thin wrapper around OpenAI embedding calls. Isolated so swapping embedding
providers later (e.g. a local model) only touches this one file.
"""

from .config import EMBED_MODEL, openai_client


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch-embed a list of strings."""
    response = openai_client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [item.embedding for item in response.data]


def embed_query(text: str) -> list[float]:
    """Embed a single query string."""
    return embed_texts([text])[0]