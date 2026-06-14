"""
src/pipeline/embed.py
---------------------
Vectorizes chunks using the OpenAI embedding API and uploads them to Qdrant.

WHAT IT DOES:
    1. Reads chunks from data/processed/chunks.jsonl
    2. Sends them in batches to OpenAI text-embedding-3-small
    3. Uploads the 1536-dimensional vectors to a Qdrant collection
    4. Records embedding cost and duration to MLflow

COST ESTIMATE:
    5000 papers × average 5 chunks = 25,000 chunks
    Each chunk averages 512 words ≈ 700 tokens
    25,000 × 700 = 17.5M tokens
    text-embedding-3-small: $0.02 / 1M tokens
    Total cost: ~$0.35 (35 cents)

USAGE:
    python -m src.pipeline.embed
    make embed
"""
from __future__ import annotations

import time
from pathlib import Path

import mlflow
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.logger import get_logger
from src.pipeline.chunk import load_chunks
from src.settings import load_config, settings

log = get_logger(__name__)

COLLECTION_NAME = "neuralgraph_papers"
EMBEDDING_MODEL = "text-embedding-3-small"
VECTOR_DIM = 1536


def create_collection(client: QdrantClient, recreate: bool = False) -> None:
    """
    Creates a vector collection in Qdrant.

    Args:
        client: Qdrant client instance
        recreate: If True, deletes and recreates the existing collection.
                  Warning: all data will be lost!
    """
    collections = [c.name for c in client.get_collections().collections]

    if COLLECTION_NAME in collections:
        if recreate:
            log.warning("collection_recreate", name=COLLECTION_NAME)
            client.delete_collection(COLLECTION_NAME)
        else:
            log.info("collection_exists", name=COLLECTION_NAME)
            return

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=VECTOR_DIM,           # text-embedding-3-small = 1536 dimensions
            distance=Distance.COSINE,  # using cosine similarity
        ),
    )
    log.info("collection_created", name=COLLECTION_NAME, dim=VECTOR_DIM)


def embed_batch(texts: list[str], openai_client: OpenAI) -> list[list[float]]:
    """
    Converts texts to embeddings.

    Args:
        texts: Texts to vectorize
        openai_client: OpenAI client instance

    Returns:
        List of vectors [[f1, f2, ..., f1536], ...]

    NOTE: The OpenAI API does not accept empty strings.
    Empty texts are replaced with a single space.
    """
    # Replace empty texts with a space
    cleaned = [t if t.strip() else " " for t in texts]

    response = openai_client.embeddings.create(
        input=cleaned,
        model=EMBEDDING_MODEL,
    )
    # Order is guaranteed: response.data[i] == cleaned[i]
    return [item.embedding for item in response.data]


def upsert_chunks(
    chunks: list[dict],
    qdrant_client: QdrantClient,
    openai_client: OpenAI,
    batch_size: int = 100,
    start_from: int = 0,
) -> int:
    """
    Uploads chunks to Qdrant.

    Args:
        chunks: List of chunk dicts
        qdrant_client: Qdrant client instance
        openai_client: OpenAI client instance
        batch_size: How many chunks to send per API request
        start_from: Starting index to resume an interrupted upload

    Returns:
        Total number of chunks uploaded
    """
    total_upserted = 0
    chunks_to_process = chunks[start_from:]

    for batch_start in range(0, len(chunks_to_process), batch_size):
        batch = chunks_to_process[batch_start : batch_start + batch_size]
        texts = [c["text"] for c in batch]

        try:
            embeddings = embed_batch(texts, openai_client)
        except Exception as e:
            log.error("embed_batch_error", batch_start=batch_start, error=str(e))
            time.sleep(5)  # Wait on rate limit error
            continue

        # Qdrant PointStruct: id, vector, payload
        import uuid
        points = [
            PointStruct(
                id=str(uuid.uuid4()),   # Random UUID — used as Qdrant ID
                vector=embedding,
                payload={
                    "chunk_id": chunk["chunk_id"],
                    "arxiv_id": chunk["arxiv_id"],
                    "title": chunk["title"],
                    "text": chunk["text"],
                    "chunk_index": chunk["chunk_index"],
                    "word_count": chunk.get("word_count", 0),
                },
            )
            for chunk, embedding in zip(batch, embeddings)
        ]

        qdrant_client.upsert(collection_name=COLLECTION_NAME, points=points)
        total_upserted += len(points)

        if (batch_start // batch_size + 1) % 10 == 0:
            log.info(
                "upsert_progress",
                upserted=total_upserted,
                total=len(chunks_to_process),
                pct=round(total_upserted / len(chunks_to_process) * 100, 1),
            )

    return total_upserted


def run_embedding_pipeline(
    chunks_path: str = "data/processed/chunks.jsonl",
    recreate_collection: bool = False,
) -> None:
    """
    Full pipeline: load chunks → embed into Qdrant → log to MLflow.
    """
    openai_client = OpenAI(api_key=settings.openai_api_key)
    qdrant_client = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,  # None for local Docker
    )

    create_collection(qdrant_client, recreate=recreate_collection)

    chunks = load_chunks(chunks_path)
    log.info("embedding_pipeline_start", chunk_count=len(chunks))

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment("embedding_pipeline")

    start_time = time.time()
    with mlflow.start_run(run_name="embed_chunks"):
        mlflow.log_params({
            "model": EMBEDDING_MODEL,
            "vector_dim": VECTOR_DIM,
            "chunk_count": len(chunks),
            "batch_size": 100,
        })

        total = upsert_chunks(chunks, qdrant_client, openai_client)

        duration = time.time() - start_time
        mlflow.log_metrics({
            "chunks_embedded": total,
            "duration_seconds": duration,
            "chunks_per_second": round(total / duration, 2),
        })

    log.info(
        "embedding_pipeline_complete",
        total_embedded=total,
        duration_s=round(duration, 1),
    )


if __name__ == "__main__":
    run_embedding_pipeline()
