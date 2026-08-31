# RAG-Based AI Document Assistant

A document-based AI assistant built using **Retrieval-Augmented Generation (RAG)** to retrieve relevant information from uploaded PDF documents.

## Features

- PDF document upload and text extraction
- Text chunking with overlapping segments
- Semantic embeddings using Sentence Transformers
- Vector storage and similarity search with ChromaDB
- Retrieval of relevant document context from natural-language queries
- REST API built with FastAPI

## Tech Stack

- Python
- FastAPI
- ChromaDB
- Sentence Transformers
- RAG (Retrieval-Augmented Generation)

## How It Works

1. A PDF document is uploaded
2. Text is extracted and divided into chunks
3. Embeddings are generated for each chunk
4. Embeddings are stored in ChromaDB
5. A user submits a natural-language question
6. The system retrieves the most relevant document chunks
7. Retrieved context can be used to generate a grounded answer

## Project Structure

- `app/` — API and application logic
- `data/chroma/` — Persistent vector database
- `requirements.txt` — Python dependencies
