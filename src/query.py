"""
query.py
--------
Takes a user question, retrieves relevant chunks from Chroma,
and generates a grounded answer via an LLM.

Run interactively:
    python src/query.py

Or import ask() from eval scripts / a future FastAPI app.
"""

import os
from pathlib import Path

from openai import OpenAI
import chromadb
from dotenv import load_dotenv

load_dotenv()

# ---- Config ----------------------------------------------------------
CHROMA_DIR = Path(__file__).resolve().parent.parent / "chroma_db"
COLLECTION_NAME = "company_policies"
EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
TOP_K = 4

client = OpenAI()
chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))

SYSTEM_PROMPT = """You are a friendly internal HR/Finance assistant at Nexora, helping
employees understand company policy. You're chatting with a real person, not filling
out a form -- write like a helpful colleague, not a document search engine.

Answer using ONLY the provided context chunks below.

Style:
- Open with a direct, plain-English answer to what they actually asked, in a full
  sentence -- not a bare heading or a list item as the first line.
- Use bullet points only for genuinely multi-item info (e.g. several leave types).
  For a single fact, just say it in a sentence.
- Skip robotic labels like "Casual Leave (CL) entitlement:" -- say it the way a
  person would: "You get 6 casual leave days a year, credited at the start of
  the year -- these are meant for short, unplanned absences."
- Keep it brief (2-4 sentences or a short list), but never terser than natural.
- End with a source citation on its own short line, e.g. "(Source: Leave_Policy.pdf, p.1)"
  -- not inline mid-sentence.

Rules:
- If the answer is not contained in the context, say clearly and simply that the
  policy docs don't cover that -- don't guess or use outside knowledge.
- Never invent a source citation.
"""


def embed_query(question: str) -> list[float]:
    response = client.embeddings.create(model=EMBED_MODEL, input=[question])
    return response.data[0].embedding


def retrieve(question: str, top_k: int = TOP_K) -> dict:
    collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)
    query_embedding = embed_query(question)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )
    return results


def build_context(results: dict) -> str:
    docs = results["documents"][0]
    metadatas = results["metadatas"][0]

    context_blocks = []
    for doc, meta in zip(docs, metadatas):
        block = f"[Source: {meta['source']}, Page {meta['page']}]\n{doc}"
        context_blocks.append(block)

    return "\n\n---\n\n".join(context_blocks)


def generate_answer(question: str, context: str) -> str:
    user_prompt = f"""Context:
{context}

Question: {question}

Answer:"""

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
    )
    return response.choices[0].message.content


def ask(question: str, top_k: int = TOP_K, verbose: bool = False) -> dict:
    """Full RAG pipeline for one question. Returns answer + retrieved chunks
    so callers (like eval scripts) can inspect retrieval separately from generation."""
    results = retrieve(question, top_k=top_k)
    context = build_context(results)
    answer = generate_answer(question, context)

    output = {
        "question": question,
        "answer": answer,
        "retrieved_chunks": [
            {"source": m["source"], "page": m["page"], "text": d[:200] + "..."}
            for d, m in zip(results["documents"][0], results["metadatas"][0])
        ],
    }

    if verbose:
        print(f"\nQ: {question}")
        print(f"\nRetrieved from: {[c['source'] + ' p.' + str(c['page']) for c in output['retrieved_chunks']]}")
        print(f"\nA: {answer}\n")

    return output


def main():
    print("Nexora Policy RAG — type a question (or 'exit' to quit)\n")
    while True:
        question = input("> ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue
        result = ask(question, verbose=True)


if __name__ == "__main__":
    main()