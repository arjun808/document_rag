from pydantic import BaseModel


class DocumentUploadOut(BaseModel):
    doc_id: str
    filename: str
    chunks: int
    status: str = "indexed"
