from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile

from app.rag.chunking import split_text_into_chunks
from app.services.embedding_service import create_embeddings
from app.services.pdf_services import extract_text_from_pdf
from app.services.vector_store import (
    search_similar_chunks,
    store_document_chunks,
)


app = FastAPI(
    title="RAG AI Assistant API",
    description="API for a document-based Retrieval-Augmented Generation assistant.",
    version="0.1.0",
)

UPLOAD_DIRECTORY = Path("data/uploads")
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

    try:
        extracted_text = extract_text_from_pdf(file_path)
    except Exception as exc:
        file_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=400,
            detail="The PDF could not be read.",
        ) from exc

    if not extracted_text.strip():
        file_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=400,
            detail="No readable text was found in the PDF.",
        )

    chunks = split_text_into_chunks(
        extracted_text,
        chunk_size=1000,
        chunk_overlap=200,
    )

    embeddings = create_embeddings(chunks)

    document_id = Path(unique_filename).stem

    chunks_stored = store_document_chunks(
        document_id=document_id,
        original_filename=original_filename,
        chunks=chunks,
        embeddings=embeddings,
    )

    return {
        "message": "PDF uploaded and processed successfully.",
        "original_filename": original_filename,
        "stored_filename": unique_filename,
        "document_id": document_id,
        "content_type": file.content_type or "application/pdf",
        "size_bytes": len(content),
        "text_characters": len(extracted_text),
        "chunks_created": len(chunks),
        "embeddings_created": len(embeddings),
        "embedding_dimensions": len(embeddings[0]) if embeddings else 0,
        "chunks_stored": chunks_stored,
        "first_chunk_preview": chunks[0][:500] if chunks else "",
    }