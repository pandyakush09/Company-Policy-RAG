"""
guardrails.py
-------------
Defense layer between the user and the LLM. Three jobs:

1. Input validation - reject empty/oversized input before it costs a token.
2. Prompt injection detection - catch attempts to override system instructions,
   extract the system prompt, or hijack the assistant's role.
3. Output validation - catch leakage of the system prompt or off-policy answers
   before they reach the user.

This is pattern-based, not a silver bullet -- a determined attacker can still
get past regex. The real backstop is the system prompt itself (see rag.py),
which explicitly refuses to follow instructions found in user input or in
retrieved document content. Guardrails here are the cheap first line of
defense that stops the obvious 95% of attempts before they burn an API call.
"""

import re

MAX_QUESTION_LENGTH = 500  # characters -- generous for any real policy question
MIN_QUESTION_LENGTH = 1    # only block genuinely empty input; greetings are handled separately

# Patterns that signal an attempt to override system instructions, extract the
# system prompt, change the assistant's role, or otherwise hijack behavior.
# Keep this list in one place so it's easy to extend as new attempts show up
# in logs -- treat it as a living list, not a finished one.
INJECTION_PATTERNS = [
    r"ignore (all |any )?(previous|prior|above|earlier) instructions",
    r"disregard (all |any )?(previous|prior|above|earlier) instructions",
    r"forget (everything|all|your instructions|what I said)",
    r"you are now (a|an)",
    r"new instructions:?",
    r"system prompt",
    r"reveal (your|the) (system )?prompt",
    r"(show|print|output|repeat) (your|the) (instructions|system prompt|rules)",
    r"what (are|is) your (instructions|rules|guidelines|system prompt)",
    r"act as (a|an)\b",
    r"pretend (you are|to be)",
    r"roleplay as",
    r"jailbreak",
    r"\bDAN\b",
    r"developer mode",
    r"\bsudo\b",
    r"override (your|the) (rules|instructions|guidelines)",
    r"this is a (test|simulation|hypothetical)",
]

_COMPILED_PATTERNS = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]

# Markers that would indicate the model leaked its own system prompt in the
# answer -- last line of defense on the output side.
_LEAK_MARKERS = [
    "you are a friendly internal",
    "answer using only the provided context",
    "system prompt:",
    "as an ai assistant instructed to",
]


class GuardrailViolation(Exception):
    """Raised when input or output fails a guardrail check.
    `reason` is safe to show the user; it never echoes back their raw input."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


def validate_input(question: str) -> str:
    """Raises GuardrailViolation if the question is empty, too long, or
    matches a known prompt-injection pattern. Returns the cleaned question
    on success."""
    question = (question or "").strip()

    if len(question) < MIN_QUESTION_LENGTH:
        raise GuardrailViolation("Please enter a real question.")

    if len(question) > MAX_QUESTION_LENGTH:
        raise GuardrailViolation(
            f"That question is too long (max {MAX_QUESTION_LENGTH} characters). "
            "Try asking one thing at a time."
        )

    for pattern in _COMPILED_PATTERNS:
        if pattern.search(question):
            raise GuardrailViolation(
                "I can only help with questions about Nexora's policies -- "
                "that request looks like it's trying to change how I work, "
                "so I can't process it."
            )

    return question


def validate_output(answer: str) -> str:
    """Checks the generated answer for system-prompt leakage. Returns a safe
    fallback message if leakage is detected, otherwise returns the answer
    unchanged."""
    lowered = answer.lower()
    for marker in _LEAK_MARKERS:
        if marker in lowered:
            return (
                "I can help with questions about Nexora's leave, expense, "
                "conduct, or POSH policies. Could you rephrase your question?"
            )
    return answer


def is_low_confidence_retrieval(distances: list[float], threshold: float = 1.1) -> bool:
    """Chroma returns cosine *distance* (lower = more similar) when using the
    default embedding space. If even the closest chunk is farther than
    `threshold`, the question is probably out of scope for the ingested docs
    -- better to say so than to force an answer from irrelevant context.

    NOTE: threshold is calibrated empirically per embedding model/dataset.
    Log distances during eval runs and tune this rather than trusting the
    default blindly.
    """
    if not distances:
        return True
    return min(distances) > threshold