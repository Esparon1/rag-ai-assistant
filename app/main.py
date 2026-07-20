from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile


app = FastAPI(
    title="RAG AI Assistant API",
    description="API for a document-based Retrieval-Augmented Generation assistant.",
    version="0.1.0",
)

UPLOAD_DIRECTORY = Path("app/data/uploads")
UPLOAD_DIRECTORY.mkdir(parents=True, exist_ok=True)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "status": "running",
        "message": "RAG AI Assistant API is working.",
    }


@app.get("/health")
def health_check() -> dict[str, str]:
    return {
        "status": "healthy",
    }


@app.post("/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
) -> dict[str, str | int]:
    if file.content_type != "application/pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported.",
        )

    original_filename = file.filename or "document.pdf"
    unique_filename = f"{uuid4()}.pdf"
    file_path = UPLOAD_DIRECTORY / unique_filename

    content = await file.read()

    if not content:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty.",
        )

    file_path.write_bytes(content)

    return {
        "message": "PDF uploaded successfully.",
        "original_filename": original_filename,
        "stored_filename": unique_filename,
        "content_type": file.content_type,
        "size_bytes": len(content),
    }