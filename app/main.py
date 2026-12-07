from fastapi import FastAPI

from app.core.config import settings
from app.schemas.chat import AnswerOut, QuestionIn

app = FastAPI(title=settings.app_name, debug=settings.debug)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AnswerOut)
async def ask(payload: QuestionIn):
    return AnswerOut(answer=f"You asked: {payload.question}")