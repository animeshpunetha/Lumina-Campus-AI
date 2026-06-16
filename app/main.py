from fastapi import FastAPI, HTTPException

from app.models import AskRequest, AskResponse
from app.services.rag_service import RAGService

app = FastAPI(title="Campus Administration Oracle v2.0")
rag_service = RAGService()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    if not payload.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    result = rag_service.answer_question(payload.query.strip())
    return AskResponse(**result)


@app.post("/query", response_model=AskResponse)
def query(payload: AskRequest) -> AskResponse:
    if not payload.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    result = rag_service.answer_question(payload.query.strip())
    return AskResponse(**result)

