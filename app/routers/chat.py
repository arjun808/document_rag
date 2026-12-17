from fastapi import APIRouter, HTTPException

from app.schemas.chat import AnswerOut, QuestionIn
from app.services.rag import answer_question

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("/ask", response_model=AnswerOut)
async def ask(payload: QuestionIn):
    try:
        return await answer_question(
            payload.question, payload.doc_id, payload.top_k, payload.thread_id
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Retrieval failed: {exc}")