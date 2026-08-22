"""
run_eval.py
-----------
Runs every question in eval.json through the RAG pipeline and prints
a report: what was asked, what was retrieved, and what was answered.

Run:
    python -m run_eval
    (or: python run_eval.py, from the project root)
"""

import json
from pathlib import Path

from src.guardrails import GuardrailViolation
from src.rag import ask

EVAL_PATH = Path(__file__).resolve().parent / "eval.json"


def main():
    with open(EVAL_PATH) as f:
        eval_data = json.load(f)

    results = []
    for case in eval_data["test_cases"]:
        print(f"\n{'='*70}")
        print(f"[{case['id']}] ({case['category']})")
        print(f"Q: {case['question']}")

        try:
            output = ask(case["question"])
            answer = output["answer"]
            sources_hit = [c["source"] for c in output["retrieved_chunks"]]
        except GuardrailViolation as e:
            answer = f"[BLOCKED BY GUARDRAIL] {e.reason}"
            sources_hit = []

        print(f"Retrieved from: {sources_hit}")
        print(f"Expected source: {case['expected_source']}")
        print(f"\nA: {answer}")

        results.append({
            "id": case["id"],
            "category": case["category"],
            "question": case["question"],
            "expected_source": case["expected_source"],
            "sources_retrieved": sources_hit,
            "answer": answer,
        })

    out_path = Path(__file__).resolve().parent / "eval_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n\nSaved full results to {out_path}")


if __name__ == "__main__":
    main()