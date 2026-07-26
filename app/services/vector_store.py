from pathlib import Path
from typing import Any

import chromadb


CHROMA_DIRECTORY = Path("data/chroma")
CHROMA_DIRECTORY.mkdir(parents=True, exist_ok=True)


client = chromadb.PersistentClient(
    path=str(CHROMA_DIRECTORY),
)


collection = client.get_or_create_collection(
    name="documents",
    metadata={
        "hnsw:space": "cosine",
    },
)


def store_document_chunks(
    document_id: str,
    original_filename: str,
    chunks: list[str],
    embeddings: list[list[float]],
) -> int:
    """
    Store document chunks, embeddings, and metadata in ChromaDB.
    """

    if not document_id.strip():
        raise ValueError("document_id cannot be empty.")

    if not original_filename.strip():
        raise ValueError("original_filename cannot be empty.")

    if len(chunks) != len(embeddings):
        raise ValueError(
            "The number of chunks must equal the number of embeddings."
        )

    if not chunks:
        return 0

    chunk_ids: list[str] = []
    metadatas: list[dict[str, Any]] = []

    for index, chunk in enumerate(chunks):
        if not chunk.strip():
            raise ValueError(
                f"Chunk at index {index} is empty."
            )

        chunk_ids.append(
            f"{document_id}_chunk_{index}"
        )

        metadatas.append(
            {
                "document_id": document_id,
                "original_filename": original_filename,
                "chunk_number": index + 1,
            }
        )

    collection.add(
        ids=chunk_ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    return len(chunk_ids)


def search_similar_chunks(
    query_embedding: list[float],
    number_of_results: int = 3,
    document_id: str | None = None,
) -> dict[str, Any]:
    """
    Search ChromaDB for chunks semantically similar
    to the supplied query embedding.

    If document_id is provided, search only inside that document.
    """

    if not query_embedding:
        raise ValueError("query_embedding cannot be empty.")

    if number_of_results < 1:
        raise ValueError(
            "number_of_results must be at least 1."
        )

    where_filter: dict[str, str] | None = None

    if document_id is not None:
        if not document_id.strip():
            raise ValueError("document_id cannot be empty.")

        where_filter = {
            "document_id": document_id,
        }

    if where_filter is None:
        available_chunks = collection.count()
    else:
        matching_chunks = collection.get(
            where=where_filter,
            include=[],
        )

        available_chunks = len(
            matching_chunks["ids"]
        )

    if available_chunks == 0:
        return {
            "ids": [[]],
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
        }

    result_limit = min(
        number_of_results,
        available_chunks,
    )

    query_arguments: dict[str, Any] = {
        "query_embeddings": [query_embedding],
        "n_results": result_limit,
        "include": [
            "documents",
            "metadatas",
            "distances",
        ],
    }

    if where_filter is not None:
        query_arguments["where"] = where_filter

    results = collection.query(
        **query_arguments
    )

    return results


def get_stored_chunks_count() -> int:
    """
    Return the total number of stored chunks.
    """

    return collection.count()


def get_document_chunks_count(
    document_id: str,
) -> int:
    """
    Return the number of chunks stored for one document.
    """

    if not document_id.strip():
        raise ValueError("document_id cannot be empty.")

    results = collection.get(
        where={
            "document_id": document_id,
        },
        include=[],
    )

    return len(results["ids"])


def delete_document_chunks(
    document_id: str,
) -> int:
    """
    Delete every chunk associated with one document.

    Return the number of chunks that existed before deletion.
    """

    if not document_id.strip():
        raise ValueError("document_id cannot be empty.")

    chunks_count = get_document_chunks_count(
        document_id
    )

    if chunks_count == 0:
        return 0

    collection.delete(
        where={
            "document_id": document_id,
        }
    )

    return chunks_count