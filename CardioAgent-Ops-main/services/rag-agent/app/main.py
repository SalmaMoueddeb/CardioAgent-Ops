from fastapi import FastAPI
from pydantic import BaseModel

from .chain import answer
from .retriever import search

app = FastAPI(title="rag-agent")


class Ask(BaseModel):
    question: str
    prediction: dict | None = None  # e.g. {"label": "murmur", "confidence": 0.87, "model": "svm_rbf"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(req: Ask):
    return answer(req.question, req.prediction)


@app.get("/search")
def raw_search(q: str, source: str | None = None, k: int = 4):
    """Debug endpoint: retrieval only, no LLM."""
    return search(q, source=source, k=k)
