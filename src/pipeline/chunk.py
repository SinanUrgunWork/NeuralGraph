"""
src/pipeline/chunk.py
---------------------
Splits paper texts into overlapping chunks.

WHAT IT DOES:
    1. Concatenates title + abstract for each paper
    2. Splits into fixed-size chunks (default 512 words)
    3. Leaves overlap (64 words) between consecutive chunks —
       this prevents context loss when sentences are cut mid-way
    4. Adds a unique ID, arxiv_id, and title to each chunk
    5. Writes to data/processed/chunks.jsonl

WHY OVERLAP?
    If the sentence "Transformer models' self-attention mechanism..."
    is cut at the end of chunk_0, it appears again at the start of chunk_1.
    This allows the embedding to fully represent the sentence.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from src.logger import get_logger
from src.settings import load_config

log = get_logger(__name__)


@dataclass
class Chunk:
    """Holds a single text fragment and its metadata."""
    chunk_id: str          # unique ID: "{arxiv_id}_chunk_{index}"
    arxiv_id: str          # which paper this belongs to
    title: str             # paper title (displayed in search results)
    text: str              # actual text content
    chunk_index: int       # which chunk within this paper
    word_count: int        # number of words in the chunk
    source_type: str       # "abstract" | "title_abstract"


def chunk_paper(
    paper: dict,
    chunk_size: int = 512,
    overlap: int = 64,
) -> list[Chunk]:
    """
    Splits a single paper into chunks.

    Args:
        paper: Paper dict from ingest.py
        chunk_size: Maximum number of words per chunk
        overlap: Number of shared words between consecutive chunks

    Algorithm:
        words = [w0, w1, ..., wN]
        chunk_0: words[0 : chunk_size]           → starts at index 0
        chunk_1: words[chunk_size-overlap : ...]  → steps back by overlap
        chunk_2: words[2*(chunk_size-overlap):]   → ...
    """
    # Title + abstract joined with a period so that the embedding receives
    # a signal that the title has ended and the abstract has begun
    full_text = f"{paper['title']}. {paper['abstract']}"
    words = full_text.split()

    chunks: list[Chunk] = []
    i = 0
    chunk_idx = 0
    step = chunk_size - overlap  # how many words to advance each iteration

    while i < len(words):
        chunk_words = words[i : i + chunk_size]
        chunk_text = " ".join(chunk_words)

        chunks.append(
            Chunk(
                chunk_id=f"{paper['arxiv_id']}_chunk_{chunk_idx}",
                arxiv_id=paper["arxiv_id"],
                title=paper["title"],
                text=chunk_text,
                chunk_index=chunk_idx,
                word_count=len(chunk_words),
                source_type="title_abstract",
            )
        )

        i += step
        chunk_idx += 1

        # Skip very short trailing chunks (fewer than 10 words is meaningless)
        if len(words) - i < 10:
            break

    return chunks


def process_all(
    input_path: str = "data/raw/papers.jsonl",
    output_path: str = "data/processed/chunks.jsonl",
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[Chunk]:
    """
    Chunks all papers and writes to JSONL.

    Args:
        input_path: Raw paper file
        output_path: Chunk output file
        chunk_size: Reads from config.yaml if None
        overlap: Reads from config.yaml if None

    Returns:
        List of all chunk objects
    """
    config = load_config()
    chunk_cfg = config["pipeline"]["chunking"]

    if chunk_size is None:
        chunk_size = chunk_cfg["chunk_size"]
    if overlap is None:
        overlap = chunk_cfg["overlap"]

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not Path(input_path).exists():
        raise FileNotFoundError(
            f"Input file not found: {input_path}\n"
            "Run 'make ingest' first."
        )

    with open(input_path, encoding="utf-8") as f:
        papers = [json.loads(line) for line in f if line.strip()]

    log.info("chunking_start", paper_count=len(papers), chunk_size=chunk_size, overlap=overlap)

    all_chunks: list[Chunk] = []
    for paper in papers:
        try:
            chunks = chunk_paper(paper, chunk_size=chunk_size, overlap=overlap)
            all_chunks.extend(chunks)
        except Exception as e:
            log.warning("chunk_error", arxiv_id=paper.get("arxiv_id"), error=str(e))
            continue

    with open(out_path, "w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")

    log.info(
        "chunking_complete",
        total_chunks=len(all_chunks),
        output=str(out_path),
        avg_chunks_per_paper=round(len(all_chunks) / max(len(papers), 1), 1),
    )

    return all_chunks


def load_chunks(path: str = "data/processed/chunks.jsonl") -> list[dict]:
    """Reads a cached chunk file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"Chunk file not found: {file_path}\n"
            "Run 'make embed' or 'python -m src.pipeline.chunk' first."
        )

    chunks = []
    with open(file_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))

    log.info("chunks_loaded", count=len(chunks))
    return chunks


if __name__ == "__main__":
    process_all()
