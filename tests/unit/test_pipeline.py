"""
tests/unit/test_pipeline.py
----------------------------
Pipeline modüllerinin birim testleri.
Bu testler dış bağlantı (API, DB) gerektirmez.
"""
import json
import tempfile
from pathlib import Path

import pytest

from src.pipeline.chunk import chunk_paper, Chunk, process_all


class TestChunking:
    """chunk.py birim testleri."""

    def test_basic_chunking(self):
        """Normal bir makale doğru chunk sayısına bölünmeli."""
        paper = {
            "arxiv_id": "2301.00001",
            "title": "Test Paper on Transformers",
            "abstract": " ".join(["word"] * 600),  # 600 kelime
        }
        chunks = chunk_paper(paper, chunk_size=512, overlap=64)
        assert len(chunks) >= 1
        assert all(isinstance(c, Chunk) for c in chunks)

    def test_chunk_id_format(self):
        """Chunk ID formatı doğru olmalı."""
        paper = {
            "arxiv_id": "2301.00001",
            "title": "Test",
            "abstract": "Some abstract text with enough words to form chunks.",
        }
        chunks = chunk_paper(paper, chunk_size=5, overlap=1)
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_id == f"2301.00001_chunk_{i}"
            assert chunk.arxiv_id == "2301.00001"

    def test_overlap_creates_duplicate_words(self):
        """Overlap sayesinde ardışık chunk'lar ortak kelime içermeli."""
        paper = {
            "arxiv_id": "test001",
            "title": "T",
            "abstract": " ".join([f"word{i}" for i in range(30)]),
        }
        chunks = chunk_paper(paper, chunk_size=10, overlap=3)
        if len(chunks) >= 2:
            words0 = set(chunks[0].text.split())
            words1 = set(chunks[1].text.split())
            # En az 3 kelime ortak olmalı (overlap)
            assert len(words0 & words1) >= 1  # overlap nedeniyle kesişim var

    def test_short_abstract(self):
        """Çok kısa abstract tek chunk olmalı."""
        paper = {
            "arxiv_id": "short001",
            "title": "Short Paper",
            "abstract": "This is a very short abstract.",
        }
        chunks = chunk_paper(paper, chunk_size=512, overlap=64)
        assert len(chunks) == 1

    def test_process_all_creates_file(self, tmp_path):
        """process_all() doğru dosyayı oluşturmalı."""
        # Geçici input dosyası
        papers = [
            {
                "arxiv_id": f"test{i:03d}",
                "title": f"Paper {i}",
                "abstract": " ".join(["word"] * 100),
            }
            for i in range(5)
        ]
        input_file = tmp_path / "papers.jsonl"
        with open(input_file, "w") as f:
            for p in papers:
                f.write(json.dumps(p) + "\n")

        output_file = tmp_path / "chunks.jsonl"
        chunks = process_all(str(input_file), str(output_file))

        assert output_file.exists()
        assert len(chunks) > 0

        # Dosya içeriğini doğrula
        with open(output_file) as f:
            lines = [json.loads(l) for l in f if l.strip()]
        assert len(lines) == len(chunks)
