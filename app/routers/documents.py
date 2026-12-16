import tempfile
import uuid
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from app.schemas.documents import DocumentUploadOut
from app.services.ingestions import ingest_pdf

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post(
    "/upload",
    response_model=DocumentUploadOut,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: UploadFile = File(...),
    doc_id: str | None = Form(default=None),
):
    safe_filename = Path(file.filename or "").name
    if not safe_filename or Path(safe_filename).suffix.lower() != ".pdf":
        await file.close()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are supported.",
        )

    tmp_path: Path | None = None
    try:
        content = await file.read()
        if not content:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty.",
            )

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)

        resolved_doc_id = (
            doc_id.strip() if doc_id and doc_id.strip() else str(uuid.uuid4())
        )
        chunks = await run_in_threadpool(
            ingest_pdf, tmp_path, resolved_doc_id, safe_filename
        )
        if chunks == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No text could be extracted from the PDF.",
            )

        return DocumentUploadOut(
            doc_id=resolved_doc_id,
            filename=safe_filename,
            chunks=chunks,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Ingestion failed: {exc}",
        )
    finally:
        await file.close()
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
