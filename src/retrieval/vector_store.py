"""
src/retrieval/vector_store.py
------------------------------
Qdrant vector database operations.

WHAT IT DOES:
    - Semantic search (query → closest chunks)
    - Collection management

HOW IT WORKS:
    1. The search query text is converted to an embedding (1536 dimensions)
    2. Qdrant compares this vector against all chunk vectors
    3. Returns the top_k closest results by cosine similarity
    4. Payload (metadata) is returned alongside the results
"""
from __future__ import annotations

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, Filter, PointStruct, VectorParams

from src.logger import get_logger
from src.settings import settings

log = get_logger(__name__)

COLLECTION_NAME = "neuralgraph_papers"
EMBEDDING_MODEL = "text-embedding-3-small"
VECTOR_DIM = 1536


class VectorStore:
    """Qdrant-based semantic search service."""

    def __init__(self):
        self.qdrant = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,  # None for local use
        )
        self.openai = OpenAI(api_key=settings.openai_api_key)
        log.info("vector_store_init", qdrant_url=settings.qdrant_url)

    def embed_query(self, query: str) -> list[float]:
        """Converts a single query to an embedding."""
        response = self.openai.embeddings.create(
            input=[query],
            model=EMBEDDING_MODEL,
        )
        return response.data[0].embedding

    def search(
        self,
        query: str,
        top_k: int = 10,
        score_threshold: float = 0.0,
        category_filter: str | None = None,
    ) -> list[dict]:
        """
        Performs semantic search.

        Args:
            query: User's question or search term
            top_k: Number of results to return
            score_threshold: Results below this value are discarded (0.0 = return all)
            category_filter: Restrict to a specific category (cs.AI, cs.LG, etc.)

        Returns:
            [{"score": 0.92, "arxiv_id": "...", "title": "...", "text": "..."}, ...]
        """
        query_vector = self.embed_query(query)

        query_filter = None
        if category_filter:
            # Qdrant filter syntax
            from qdrant_client.models import FieldCondition, Filter, MatchValue
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="primary_category",
                        match=MatchValue(value=category_filter),
                    )
                ]
            )

        response = self.qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=top_k,
            score_threshold=score_threshold if score_threshold > 0 else None,
            query_filter=query_filter,
            with_payload=True,   # Also fetch metadata
        )
        results = response.points

        return [
            {
                "score": round(r.score, 4),
                "chunk_id": r.payload.get("chunk_id"),
                "arxiv_id": r.payload.get("arxiv_id"),
                "title": r.payload.get("title"),
                "text": r.payload.get("text"),
                "chunk_index": r.payload.get("chunk_index"),
            }
            for r in results
        ]

    def get_collection_info(self) -> dict:
        """Returns collection statistics."""
        try:
            info = self.qdrant.get_collection(COLLECTION_NAME)
            return {
                "name": COLLECTION_NAME,
                "vector_count": info.vectors_count,
                "status": info.status,
            }
        except Exception as e:
            return {"error": str(e)}
