"""
api.py
------
FastAPI backend exposing the RAG pipeline over HTTP.

Run:
    uvicorn api:app --reload --port 8000

Then open http://localhost:8000/docs for interactive API docs,
or point the frontend (index.html) at it.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.query import ask

app = FastAPI(title="Nexora Policy RAG API")

# Allow the local frontend (served from a different port/file) to call this API.
# In production, lock allow_origins down to your actual domain.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class QuestionRequest(BaseModel):
    question: str
    top_k: int = 4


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
def ask_question(req: QuestionRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = ask(question, top_k=req.top_k)
    except Exception as e:
        # In production, log the full exception server-side and return
        # a generic message -- don't leak internals to the client.
        raise HTTPException(status_code=500, detail=f"Failed to process question: {e}")

    return result