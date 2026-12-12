from pathlib import Path

from app.services.ingestions import ingest_pdf

count = ingest_pdf(Path("sample.pdf"), "test1", "sample.pdf")
print("Chunks saved:", count)