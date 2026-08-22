"""
api.py
------
FastAPI backend exposing the RAG pipeline over HTTP, with:
- Guardrail enforcement (prompt injection / scope / length) via src.guardrails,
  wired in through src.rag.ask()
- Per-IP rate limiting via slowapi, so one client can't burn through your
  OpenAI budget by hammering /ask

Run:
    uvicorn api:app --reload --port 8000

Then open http://localhost:8000/docs for interactive API docs.
"""

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from src.guardrails import GuardrailViolation
from src.rag import ask

app = FastAPI(title="Nexora Policy RAG API")

# ---- Rate limiting ---------------------------------------------------------
# Keyed by client IP. Tune the limits per route based on real cost:
# /ask hits the LLM (expensive), /health does not (cheap, generous limit).
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# ---- CORS -------------------------------------------------------------------
# Wide open for local dev. Lock this down to your real domain before
# deploying (e.g. allow_origins=["https://kushdevops.xyz"]).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class HistoryTurn(BaseModel):
    question: str
    answer: str


class QuestionRequest(BaseModel):
    question: str = Field(..., max_length=1000)  # hard cap before it even reaches guardrails
    top_k: int = Field(default=4, ge=1, le=10)
    history: list[HistoryTurn] = Field(default_factory=list)  # prior turns, oldest first


class RetrievedChunk(BaseModel):
    source: str
    page: int
    text: str


class AnswerResponse(BaseModel):
    question: str
    answer: str
    retrieved_chunks: list[RetrievedChunk]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AnswerResponse)
@limiter.limit("10/minute")
def ask_question(request: Request, req: QuestionRequest):
    try:
        history = [{"question": t.question, "answer": t.answer} for t in req.history[-6:]]
        result = ask(req.question, top_k=req.top_k, history=history)
    except GuardrailViolation as e:
        # 400, not 500 -- this is a rejected request, not a server failure.
        # e.reason is guardrail-authored and safe to show the user directly.
        raise HTTPException(status_code=400, detail=e.reason)
    except Exception as e:
        # Don't leak internals (stack traces, API errors) to the client.
        # In production, log the full exception server-side here.
        raise HTTPException(status_code=500, detail="Something went wrong answering that question.")

    return result