"""
src/pipeline/ingest.py
----------------------
Fetches papers from the ArXiv API and writes them to data/raw/papers.jsonl.

USAGE:
    python -m src.pipeline.ingest
    make ingest

WHAT IT DOES:
    1. Queries the specified categories using the arxiv library
    2. Extracts metadata for each paper as a dict
    3. Writes to disk in JSONL format (one paper per line)
    4. Rate limiting: waits delay_seconds to avoid overwhelming arxiv.org
    5. On failure, retries via tenacity

COST: $0 — ArXiv is completely free and requires no API key.
TIME: ~30-40 minutes for ~5000 papers (due to rate limiting)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import arxiv
from tenacity import retry, stop_after_attempt, wait_exponential

from src.logger import get_logger
from src.settings import load_config

log = get_logger(__name__)


def build_query(categories: list[str]) -> str:
    """
    Builds an ArXiv search query.
    Example output: "cat:cs.AI OR cat:cs.LG OR cat:cs.CL"

    ArXiv query syntax:
        cat:<category>  → papers in that category only
        OR              → multiple categories
    """
    return " OR ".join(f"cat:{cat}" for cat in categories)


@retry(
    stop=stop_after_attempt(3),          # at most 3 attempts
    wait=wait_exponential(min=2, max=30), # exponentially increasing wait between attempts
)
def fetch_single_batch(
    client: arxiv.Client,
    search: arxiv.Search,
) -> list[dict]:
    """
    Fetches a single batch.
    On network error, tenacity automatically retries.
    """
    papers = []
    for paper in client.results(search):
        record = {
            "arxiv_id": paper.entry_id.split("/")[-1],  # "2301.00001v1" → "2301.00001v1"
            "title": paper.title,
            "abstract": paper.summary,
            "authors": [a.name for a in paper.authors],
            "categories": paper.categories,
            "published": paper.published.isoformat(),
            "updated": paper.updated.isoformat(),
            "doi": paper.doi,
            "links": [str(link) for link in paper.links],
            # primary_category: the paper's main category (cs.AI, cs.LG, etc.)
            "primary_category": paper.primary_category,
        }
        papers.append(record)
    return papers


def fetch_papers(
    categories: list[str] | None = None,
    max_results: int = 5000,
    output_dir: str = "data/raw",
    page_size: int = 100,
    delay_seconds: float = 3.0,
) -> list[dict]:
    """
    Main function. Uses config.yaml values, can be overridden with parameters.

    Args:
        categories: ArXiv categories to fetch. Reads from config if None.
        max_results: Total number of papers. Warning: large numbers take a long time.
        output_dir: Directory where the JSONL file will be written.
        page_size: How many papers per API request. Max 100.
        delay_seconds: Wait time between API requests (rate limiting).

    Returns:
        List of paper dicts.
    """
    config = load_config()
    if categories is None:
        categories = config["pipeline"]["arxiv"]["categories"]

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    log.info(
        "arxiv_fetch_start",
        categories=categories,
        max_results=max_results,
    )

    # ArXiv client — manages rate limiting via page_size and delay_seconds
    client = arxiv.Client(
        page_size=page_size,
        delay_seconds=delay_seconds,
        num_retries=3,
    )

    query = build_query(categories)
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate,  # newest first
        sort_order=arxiv.SortOrder.Descending,
    )

    papers: list[dict] = []
    start_time = time.time()

    try:
        for paper in client.results(search):
            record = {
                "arxiv_id": paper.entry_id.split("/")[-1],
                "title": paper.title,
                "abstract": paper.summary,
                "authors": [a.name for a in paper.authors],
                "categories": paper.categories,
                "published": paper.published.isoformat(),
                "updated": paper.updated.isoformat(),
                "doi": paper.doi,
                "links": [str(link) for link in paper.links],
                "primary_category": paper.primary_category,
            }
            papers.append(record)

            # Log every 100 papers
            if len(papers) % 100 == 0:
                elapsed = time.time() - start_time
                log.info(
                    "fetch_progress",
                    count=len(papers),
                    elapsed_s=round(elapsed, 1),
                )

    except Exception as e:
        log.error("arxiv_fetch_error", error=str(e), fetched_so_far=len(papers))
        if not papers:
            raise

    # Write as JSONL (one JSON object per line)
    out_file = output_path / "papers.jsonl"
    with open(out_file, "w", encoding="utf-8") as f:
        for p in papers:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    duration = time.time() - start_time
    log.info(
        "arxiv_fetch_complete",
        total_papers=len(papers),
        output=str(out_file),
        duration_s=round(duration, 1),
    )

    return papers


def load_papers(path: str = "data/raw/papers.jsonl") -> list[dict]:
    """
    Reads a previously fetched JSONL file.
    Uses cached data without making another API call.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"Paper file not found: {file_path}\n"
            "Run 'make ingest' or 'python -m src.pipeline.ingest' first."
        )

    papers = []
    with open(file_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                papers.append(json.loads(line))

    log.info("papers_loaded", count=len(papers), path=str(file_path))
    return papers


if __name__ == "__main__":
    # When run directly, all settings are read from config.yaml
    fetch_papers()
