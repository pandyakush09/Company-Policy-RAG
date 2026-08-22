"""
config.py
---------
Single source of truth for paths, model names, and shared clients.
Every other module imports from here instead of re-reading env vars
or re-instantiating clients -- keeps config drift from happening as
the project grows.
"""

from pathlib import Path

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ---- Paths -----------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
POLICY_DIR = PROJECT_ROOT / "Policy_Files"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"

# ---- Models ------------------------------------------------------------
EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"

# ---- Chunking ------------------------------------------------------------
CHUNK_SIZE = 800       # characters
CHUNK_OVERLAP = 150

# ---- Retrieval / generation ------------------------------------------------
TOP_K = 4
MAX_ANSWER_TOKENS = 400          # cost guardrail: cap generation length
LOW_CONFIDENCE_DISTANCE = 1.1    # see guardrails.is_low_confidence_retrieval

# ---- Collection name ------------------------------------------------------
COLLECTION_NAME = "company_policies"

# ---- Shared clients (instantiated once, imported everywhere) --------------
openai_client = OpenAI()  # reads OPENAI_API_KEY from env via load_dotenv() above
chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))


def get_collection():
    """Returns the shared Chroma collection, creating it if it doesn't exist."""
    return chroma_client.get_or_create_collection(name=COLLECTION_NAME)