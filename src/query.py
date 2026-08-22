"""
query.py
--------
Thin CLI wrapper around the shared RAG pipeline in rag.py.

Run interactively:
    python src/query.py
"""

from .guardrails import GuardrailViolation
from .rag import ask


def main():
    print("Nexora Policy RAG — type a question (or 'exit' to quit)\n")
    history = []
    while True:
        question = input("> ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue

        try:
            result = ask(question, history=history)
        except GuardrailViolation as e:
            print(f"\n[blocked] {e.reason}\n")
            continue

        sources = [f"{c['source']} p.{c['page']}" for c in result["retrieved_chunks"]]
        print(f"\nRetrieved from: {sources}")
        print(f"\nA: {result['answer']}\n")

        history.append({"question": question, "answer": result["answer"]})


if __name__ == "__main__":
    main()