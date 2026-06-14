"""
src/pipeline/graph_builder.py
------------------------------
Creates and manages the Neo4j Knowledge Graph.

GRAPH SCHEMA:
    (Paper)-[:AUTHORED_BY]->(Author)
    (Paper)-[:BELONGS_TO]->(Category)
    (Paper)-[:SEMANTICALLY_SIMILAR {score: 0.92}]->(Paper)

NEO4J CORE CONCEPTS:
    - Node: Paper, Author, Category
    - Relationship (edge): AUTHORED_BY, BELONGS_TO, SEMANTICALLY_SIMILAR
    - Property: attributes of each node/edge (title, score, etc.)
    - MERGE: "update if exists, create if not" — idempotent operation
    - Cypher: Neo4j's query language (similar to SQL but for graphs)

USAGE:
    python -m src.pipeline.graph_builder
    make build-graph
"""
from __future__ import annotations

import json
from pathlib import Path

import mlflow
from neo4j import GraphDatabase
from neo4j.exceptions import ServiceUnavailable
from tenacity import retry, stop_after_attempt, wait_exponential

from src.logger import get_logger
from src.settings import load_config, settings

log = get_logger(__name__)


class GraphBuilder:
    """
    Manages the Neo4j graph.

    CONNECTION:
        - URI: bolt://localhost:7687 (local Docker)
        - Bolt protocol: Neo4j's binary protocol, faster than HTTP
        - auth: (user, password) tuple
    """

    def __init__(
        self,
        uri: str | None = None,
        user: str | None = None,
        password: str | None = None,
    ):
        self.uri = uri or settings.neo4j_uri
        self.user = user or settings.neo4j_user
        self.password = password or settings.neo4j_password

        # Driver manages a connection pool and is thread-safe
        self.driver = GraphDatabase.driver(
            self.uri,
            auth=(self.user, self.password),
            max_connection_lifetime=300,      # renew connection after 5 minutes
            max_connection_pool_size=50,       # maximum concurrent connections
        )
        log.info("neo4j_connected", uri=self.uri)

    def close(self) -> None:
        """Close the driver. Called automatically by the context manager."""
        self.driver.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def verify_connectivity(self) -> bool:
        """Tests the Neo4j connection."""
        try:
            self.driver.verify_connectivity()
            return True
        except ServiceUnavailable as e:
            log.error("neo4j_unreachable", error=str(e))
            return False

    def create_indexes(self) -> None:
        """
        Creates indexes for performance.
        An index enables fast lookups by a specific property.

        Cypher syntax:
            CREATE INDEX <name> IF NOT EXISTS
            FOR (n:<Label>) ON (n.<property>)

        IF NOT EXISTS: idempotent — no error if called multiple times.
        """
        indexes = [
            ("paper_arxiv_id", "Paper", "arxiv_id"),
            ("author_name", "Author", "name"),
            ("category_name", "Category", "name"),
        ]

        with self.driver.session() as session:
            for idx_name, label, prop in indexes:
                session.run(
                    f"CREATE INDEX {idx_name} IF NOT EXISTS "
                    f"FOR (n:{label}) ON (n.{prop})"
                )
                log.info("index_created", name=idx_name)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    def ingest_papers(self, papers: list[dict], batch_size: int = 100) -> int:
        """
        Loads papers into Neo4j.

        Cypher explanation:
            MERGE (p:Paper {arxiv_id: $arxiv_id})
                → find Paper node by arxiv_id, create if not found
            SET p.title = $title, p.abstract = $abstract
                → update properties
            MERGE (a:Author {name: $name})
                → find/create Author node
            MERGE (p)-[:AUTHORED_BY]->(a)
                → create relationship between Paper and Author

        Args:
            papers: List of paper dicts
            batch_size: Number of papers to process in a single transaction

        Returns:
            Total number of papers processed
        """
        total = 0

        # Process in batches — avoid large transactions
        for i in range(0, len(papers), batch_size):
            batch = papers[i : i + batch_size]

            with self.driver.session() as session:
                # Transaction: either all succeed or none do
                with session.begin_transaction() as tx:
                    for paper in batch:
                        # 1. Create/update Paper node
                        tx.run(
                            """
                            MERGE (p:Paper {arxiv_id: $arxiv_id})
                            SET p.title = $title,
                                p.abstract = $abstract,
                                p.published = $published,
                                p.doi = $doi,
                                p.primary_category = $primary_category
                            """,
                            arxiv_id=paper["arxiv_id"],
                            title=paper["title"],
                            abstract=paper["abstract"],
                            published=paper["published"],
                            doi=paper.get("doi", ""),
                            primary_category=paper.get("primary_category", ""),
                        )

                        # 2. Author nodes and AUTHORED_BY relationships
                        for author_name in paper.get("authors", []):
                            tx.run(
                                """
                                MERGE (a:Author {name: $name})
                                WITH a
                                MATCH (p:Paper {arxiv_id: $arxiv_id})
                                MERGE (p)-[:AUTHORED_BY]->(a)
                                """,
                                name=author_name,
                                arxiv_id=paper["arxiv_id"],
                            )

                        # 3. Category nodes and BELONGS_TO relationships
                        for category in paper.get("categories", []):
                            tx.run(
                                """
                                MERGE (c:Category {name: $name})
                                WITH c
                                MATCH (p:Paper {arxiv_id: $arxiv_id})
                                MERGE (p)-[:BELONGS_TO]->(c)
                                """,
                                name=category,
                                arxiv_id=paper["arxiv_id"],
                            )

                    tx.commit()

            total += len(batch)
            if (i // batch_size + 1) % 10 == 0:
                log.info("ingest_progress", processed=total, total=len(papers))

        log.info("ingest_complete", total_papers=total)
        return total

    def add_semantic_edges(
        self,
        similar_pairs: list[tuple[str, str, float]],
        threshold: float = 0.85,
    ) -> int:
        """
        Adds pairs obtained from embedding similarity as SEMANTICALLY_SIMILAR edges.

        Args:
            similar_pairs: (arxiv_id_a, arxiv_id_b, cosine_score) tuples
            threshold: Pairs below this value are not added

        Cypher explanation:
            MATCH (a:Paper {arxiv_id: $id_a})
            MATCH (b:Paper {arxiv_id: $id_b})
            MERGE (a)-[r:SEMANTICALLY_SIMILAR]->(b)
            SET r.score = $score
                → Update score if relationship exists, create it if not
        """
        added = 0
        with self.driver.session() as session:
            for id_a, id_b, score in similar_pairs:
                if score < threshold:
                    continue  # Skip pairs below threshold

                session.run(
                    """
                    MATCH (a:Paper {arxiv_id: $id_a})
                    MATCH (b:Paper {arxiv_id: $id_b})
                    MERGE (a)-[r:SEMANTICALLY_SIMILAR]->(b)
                    SET r.score = $score
                    """,
                    id_a=id_a,
                    id_b=id_b,
                    score=score,
                )
                added += 1

        log.info("semantic_edges_added", count=added, threshold=threshold)
        return added

    def get_paper_neighborhood(
        self,
        arxiv_id: str,
        depth: int = 1,
        limit: int = 10,
    ) -> list[dict]:
        """
        Used during RAG: fetches graph neighbors of a paper.

        The significance of this method: in addition to papers found by vector
        search alone, we also retrieve their neighbors. This is the "Graph Expansion" step.

        Cypher explanation:
            MATCH (p:Paper {arxiv_id: $arxiv_id})-[*1..$depth]-(neighbor:Paper)
                → find neighbors via any relationship within 1 to depth hops
                → [*1..1] = direct neighbors
                → [*1..2] = neighbors of neighbors

        Args:
            arxiv_id: ID of the center paper
            depth: How many hops to traverse (1 or 2 is sufficient)
            limit: Maximum number of neighbors to return

        Returns:
            List of neighboring papers
        """
        # Neo4j 5.x: variable-length path bounds must be literals, not parameters.
        # depth is a trusted int from config, safe to interpolate.
        cypher = f"""
                MATCH (p:Paper {{arxiv_id: $arxiv_id}})-[*1..{int(depth)}]-(neighbor:Paper)
                WHERE neighbor.arxiv_id <> $arxiv_id
                RETURN DISTINCT
                    neighbor.arxiv_id AS id,
                    neighbor.title AS title,
                    neighbor.abstract AS abstract,
                    neighbor.published AS published
                LIMIT $limit
                """
        with self.driver.session() as session:
            result = session.run(cypher, arxiv_id=arxiv_id, limit=limit)
            return [dict(record) for record in result]

    def get_stats(self) -> dict:
        """Returns graph statistics — used for health checks."""
        with self.driver.session() as session:
            counts = {}
            for label in ["Paper", "Author", "Category"]:
                result = session.run(f"MATCH (n:{label}) RETURN count(n) AS cnt")
                counts[label.lower() + "_count"] = result.single()["cnt"]

            edge_result = session.run("MATCH ()-[r:SEMANTICALLY_SIMILAR]->() RETURN count(r) AS cnt")
            counts["semantic_edges"] = edge_result.single()["cnt"]

        return counts


def run_graph_pipeline(
    papers_path: str = "data/raw/papers.jsonl",
    recreate_indexes: bool = True,
) -> None:
    """Full pipeline: read papers → build graph → log to MLflow."""
    config = load_config()

    papers = []
    with open(papers_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                papers.append(json.loads(line))

    log.info("graph_pipeline_start", paper_count=len(papers))

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment("graph_pipeline")

    with GraphBuilder() as gb:
        if not gb.verify_connectivity():
            raise ConnectionError("Could not connect to Neo4j. Is Docker running?")

        with mlflow.start_run(run_name="build_graph"):
            if recreate_indexes:
                gb.create_indexes()

            total = gb.ingest_papers(papers)
            stats = gb.get_stats()

            mlflow.log_params({"paper_count": len(papers)})
            mlflow.log_metrics(stats)

    log.info("graph_pipeline_complete", stats=stats)


if __name__ == "__main__":
    run_graph_pipeline()
