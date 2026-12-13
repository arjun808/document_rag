from pydantic import BaseModel, Field


class QuestionIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    doc_id: str | None = None          # None = search all documents
    top_k: int = Field(default=4, ge=1, le=10)


class Source(BaseModel):
    filename: str
    page: int | None = None
    snippet: str


class AnswerOut(BaseModel):
    answer: str
    sources: list[Source] = []