from fastapi import APIRouter

from app.schemas.chat import AnswerOut, QuestionIn

router = APIRouter(prefix="/chat", tags=["chat","ksjdbf"])


@router.post("/ask", response_model=AnswerOut)
async def ask(payload: QuestionIn):
    return AnswerOut(answer=f"You asked: {payload.question}")