"""
src/retrieval/hybrid_rag.py
----------------------------
Hybrid Graph-RAG: Vector Search + Graph Expansion

STANDARD RAG:
    query → embed → Qdrant search → top-k chunks → LLM

THIS SYSTEM:
    query → embed → Qdrant search → top-k chunks
                                         |
                                    Graph Expansion:
                                    For each chunk's paper,
                                    find neighboring papers in Neo4j
                                         |
                                    Combined context → LLM

WHY IS THIS BETTER?
    Vector search: finds what is "semantically close to the text"
    Graph expansion: also adds STRUCTURAL knowledge such as
    "other papers by the same author", "semantic neighbors on the same topic",
    "related papers in the same category".

    This additional context:
    - Reduces hallucination (model relies on broader evidence)
    - Increases completeness (related concepts are more fully covered)
    - Increases faithfulness (answer is grounded in more context)
"""
from __future__ import annotations

from src.logger import get_logger
from src.pipeline.graph_builder import GraphBuilder
from src.retrieval.vector_store import VectorStore
from src.settings import load_config

log = get_logger(__name__)


class HybridGraphRAG:
    """
    Retrieval system that combines a Vector Store with a Knowledge Graph.
    """

    def __init__(
        self,
        vector_store: VectorStore | None = None,
        graph_builder: GraphBuilder | None = None,
        config: dict | None = None,
    ):
        cfg = config or load_config()
        retrieval_cfg = cfg.get("retrieval", {})

        self.vector_top_k: int = retrieval_cfg.get("vector_top_k", 5)
        self.graph_depth: int = retrieval_cfg.get("graph_expansion_depth", 1)
        self.max_expansions: int = retrieval_cfg.get("max_graph_expansions", 5)

        # Lazy init: create instances if not injected from outside
        self.vs = vector_store or VectorStore()
        self.gb = graph_builder or GraphBuilder()

        log.info(
            "hybrid_rag_init",
            vector_top_k=self.vector_top_k,
            graph_depth=self.graph_depth,
        )

    def retrieve(self, query: str, mode: str = "hybrid") -> dict:
        """
        Main retrieval method.

        Args:
            query: Search query
            mode: "hybrid" | "vector_only"
                  "vector_only" can be used to compare against naive RAG

        Returns:
            {
                "query": str,
                "context": [{"source": "vector"|"graph", "arxiv_id": ..., ...}],
                "vector_count": int,
                "graph_expansion_count": int,
            }
        """
        # ── Step 1: Vector Search ─────────────────────────────────
        vector_results = self.vs.search(query, top_k=self.vector_top_k)
        log.info("vector_search_done", query=query[:50], result_count=len(vector_results))

        # Track which arxiv_ids have already been seen
        seen_ids: set[str] = {r["arxiv_id"] for r in vector_results}
        context_items: list[dict] = []

        for r in vector_results:
            context_items.append({
                "source": "vector",
                "arxiv_id": r["arxiv_id"],
                "title": r["title"],
                "text": r["text"],
                "score": r["score"],
            })

        # ── Step 2: Graph Expansion (hybrid mode only) ─────────
        graph_expansion_count = 0

        if mode == "hybrid":
            for result in vector_results:
                try:
                    neighbors = self.gb.get_paper_neighborhood(
                        result["arxiv_id"],
                        depth=self.graph_depth,
                        limit=self.max_expansions,
                    )
                except Exception as e:
                    log.warning("graph_expansion_error", arxiv_id=result["arxiv_id"], error=str(e))
                    continue

                for neighbor in neighbors:
                    if neighbor["id"] not in seen_ids:
                        context_items.append({
                            "source": "graph",
                            "arxiv_id": neighbor["id"],
                            "title": neighbor.get("title", ""),
                            "text": (neighbor.get("abstract") or "")[:500],  # first 500 chars of abstract
                            "score": 0.0,  # Came from graph, no cosine score
                        })
                        seen_ids.add(neighbor["id"])
                        graph_expansion_count += 1

                        if graph_expansion_count >= self.max_expansions:
                            break

                if graph_expansion_count >= self.max_expansions:
                    break

        log.info(
            "retrieval_done",
            vector_count=len(vector_results),
            graph_expansion_count=graph_expansion_count,
        )

        return {
            "query": query,
            "context": context_items,
            "vector_count": len(vector_results),
            "graph_expansion_count": graph_expansion_count,
        }

    def format_context_for_llm(self, retrieval_result: dict) -> str:
        """
        Converts context into a format the LLM can understand.

        Each item is numbered and its source is indicated.
        The LLM can use these sources when citing information.
        """
        lines = []
        for i, item in enumerate(retrieval_result["context"], start=1):
            source_tag = f"[SOURCE={item['source'].upper()}]"
            lines.append(
                f"[{i}] {source_tag} Title: {item['title']}\n"
                f"Content: {item['text']}\n"
            )
        return "\n---\n".join(lines)

    def retrieve_and_format(self, query: str, mode: str = "hybrid") -> tuple[dict, str]:
        """Convenience method: retrieve + format in a single call."""
        result = self.retrieve(query, mode=mode)
        formatted = self.format_context_for_llm(result)
        return result, formatted
