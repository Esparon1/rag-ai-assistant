from fastapi import FastAPI

app = FastAPI(
    title="RAG AI Assistant API",
    description="Document-based AI assistant using Retrieval-Augmented Generation.",
    version="0.1.0",
)


@app.get("/")
def root():
    return {
        "status": "running",
        "message": "RAG AI Assistant API is working."
    }