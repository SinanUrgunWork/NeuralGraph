# NeuralGraph — Production LLMOps Platform

> Hybrid Graph-RAG + Multi-Agent AI Research System built on Neo4j, Qdrant, LangGraph, and GPT-4o

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green?logo=fastapi)](https://fastapi.tiangolo.com)
[![Neo4j](https://img.shields.io/badge/Neo4j-5.x-008CC1?logo=neo4j)](https://neo4j.com)
[![Qdrant](https://img.shields.io/badge/Qdrant-1.8-orange)](https://qdrant.tech)
[![MLflow](https://img.shields.io/badge/MLflow-2.12-blue)](https://mlflow.org)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker)](https://docker.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.1-purple)](https://langchain-ai.github.io/langgraph/)
[![Evaluation](https://img.shields.io/badge/LLM%20Judge-8.49%2F10-brightgreen)](#evaluation-results)

---

## Overview

NeuralGraph is a production-ready LLMOps platform that combines **Knowledge Graph reasoning** with **semantic vector search** to answer complex AI research queries. The system ingests 5,000+ ArXiv papers, constructs a Neo4j knowledge graph, and routes queries through a multi-agent LangGraph pipeline that plans, retrieves, reasons, and self-critiques before returning an answer.

**Why Hybrid Graph-RAG over standard RAG?**

Standard RAG retrieves text chunks by embedding similarity alone. NeuralGraph adds a graph traversal step after vector search — expanding results through Neo4j relationships to surface non-obvious connections between papers (co-authorship networks, shared research categories, semantic similarity edges). This captures reasoning chains that pure vector search misses.

---

## Architecture

![NeuralGraph Architecture](docs/architecture.svg)

---

## Key Features

- **Hybrid Graph-RAG** — Vector similarity search (Qdrant) combined with Neo4j graph traversal. Retrieval expands outward through `AUTHORED_BY`, `BELONGS_TO`, and `SEMANTICALLY_SIMILAR` edges to surface non-obvious connections between papers.

- **Multi-Agent Pipeline (LangGraph)** — Four-node state machine: Planner decomposes the query into sub-queries; Retriever fetches and formats context; Reasoner synthesizes the final answer; Critic scores confidence and triggers re-planning if quality is insufficient.

- **Automated Evaluation** — RAGAS framework (faithfulness, answer_relevancy) + GPT-4o as LLM-as-Judge (accuracy, clarity, completeness scored 0–10). Regression gate blocks model degradation in CI/CD.

- **MLflow Experiment Tracking** — Every evaluation run is logged with metrics, parameters, and artifacts. The regression tracker compares against configurable thresholds and marks runs PASSED/FAILED.

- **QLoRA Fine-tuning** — Mistral-7B-Instruct-v0.2 fine-tuning pipeline using PEFT/LoRA with 4-bit quantization (bitsandbytes). Generates domain-adapted training data from ingested papers.

- **Production Serving** — FastAPI with Prometheus metrics middleware (`/metrics`), structured JSON logging (structlog), retry logic (tenacity), and health checks. vLLM integration for serving fine-tuned models.

- **Full Observability** — Grafana dashboards (pre-built JSON), Prometheus scraping, per-request latency tracking (mean 6.5s, p95 10.7s on 99 benchmark samples).

- **GitHub Actions CI/CD** — Automated linting (ruff), type checking (mypy), unit/integration tests (pytest), and evaluation gate that exits non-zero if quality thresholds are breached.

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| **Knowledge Graph** | Neo4j 5.x — Paper, Author, Category nodes with AUTHORED_BY / BELONGS_TO / SEMANTICALLY_SIMILAR edges |
| **Vector Store** | Qdrant — text-embedding-3-small (1536-dim), Cosine similarity |
| **Agent Framework** | LangGraph — stateful multi-agent state machine |
| **LLMs** | GPT-4o (reasoning), GPT-4o-mini (planning, critiquing, evaluation) |
| **Evaluation** | RAGAS + custom LLM-as-Judge (GPT-4o) |
| **Experiment Tracking** | MLflow 2.12 |
| **Fine-tuning** | Mistral-7B + PEFT/QLoRA + bitsandbytes 4-bit quantization |
| **Serving** | FastAPI + Uvicorn + vLLM |
| **Monitoring** | Prometheus + Grafana |
| **CI/CD** | GitHub Actions |
| **Infrastructure** | Docker Compose (local) + Kubernetes YAML (production) |
| **Config** | pydantic-settings + YAML |
| **Logging** | structlog (structured JSON) |

---

## Evaluation Results

Evaluated on 99 AI/ML research questions generated from ArXiv paper abstracts.

### LLM-as-Judge (GPT-4o scoring 0–10)

| Metric | Score | Gate Threshold | Status |
|--------|-------|----------------|--------|
| Accuracy | **8.49 / 10** | 7.0 | PASSED |
| Clarity | **8.97 / 10** | — | — |
| Completeness | **7.81 / 10** | — | — |

### RAGAS Metrics (0–1)

| Metric | Score | Gate Threshold | Status |
|--------|-------|----------------|--------|
| Answer Relevancy | **0.894** | 0.70 | PASSED |
| Faithfulness | **0.182** | 0.10 | PASSED |

### Latency

| Metric | Value |
|--------|-------|
| Mean | 6.5s |
| p50 | 5.9s |
| p95 | 10.7s |

All regression gate thresholds **PASSED**. Results tracked in MLflow under experiment `neuralgraph_evaluation`.

---

## Quick Start

### Prerequisites

- Docker Desktop
- Python 3.11+
- OpenAI API key

### 1. Clone and configure

```bash
git clone https://github.com/YOUR_USERNAME/neuralgraph.git
cd neuralgraph
cp .env.example .env
# Edit .env — add your OPENAI_API_KEY
```

Required `.env` values:

```env
OPENAI_API_KEY=sk-...
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=neuralgraph123
QDRANT_URL=http://localhost:6333
MLFLOW_TRACKING_URI=http://localhost:5000
```

### 2. Start infrastructure

```bash
make infra-up
```

| Service | URL | Credentials |
|---------|-----|-------------|
| Neo4j Browser | http://localhost:7474 | neo4j / neuralgraph123 |
| Qdrant Dashboard | http://localhost:6333/dashboard | — |
| MLflow UI | http://localhost:5000 | — |
| Grafana | http://localhost:3000 | admin / admin |

### 3. Install Python dependencies

```bash
python -m venv .venv
source .venv/bin/activate      # macOS/Linux
# .venv\Scripts\activate       # Windows
pip install -e ".[dev]"
```

### 4. Run the full pipeline

```bash
make ingest       # Fetch 5,000 ArXiv papers
make chunk        # Split into 512-token chunks with 64-token overlap
make embed        # Generate embeddings and upsert to Qdrant
make build-graph  # Construct Neo4j knowledge graph
make serve        # Start FastAPI on :8000
```

### 5. Query the API

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the key innovations in chain-of-thought prompting?"}'
```

### 6. Run evaluation

```bash
make evaluate
# Results: eval_results.json
# MLflow run: http://localhost:5000
```

---

## All Make Commands

```bash
make ingest          # Ingest ArXiv papers → data/raw/papers.jsonl
make chunk           # Chunk papers → data/processed/chunks.jsonl
make embed           # Embed chunks → Qdrant
make build-graph     # Build Neo4j knowledge graph
make serve           # Start FastAPI server (port 8000)
make evaluate        # Full evaluation suite + MLflow regression gate
make finetune        # Fine-tune Mistral-7B with QLoRA (GPU required)
make test            # pytest
make lint            # ruff + mypy
make infra-up        # Start Docker services
make infra-down      # Stop Docker services
```

---

## API Reference

### `POST /query`

Run a research query through the multi-agent pipeline.

**Request:**
```json
{
  "question": "What is the main contribution of LoRA?",
  "mode": "hybrid"
}
```

`mode`: `"hybrid"` (graph + vector) or `"vector_only"` (naive RAG baseline).

**Response:**
```json
{
  "answer": "LoRA introduces low-rank decomposition of weight update matrices...",
  "sources": ["2106.09685", "2305.14314"],
  "confidence": 0.87,
  "retrieval_mode": "hybrid",
  "latency_ms": 4821
}
```

### `GET /health`

Returns `{"status": "ok"}`.

### `GET /metrics`

Prometheus metrics endpoint.

---

## Project Structure

```
neuralgraph/
├── src/
│   ├── pipeline/
│   │   ├── ingest.py          # ArXiv API → JSONL
│   │   ├── chunk.py           # Text chunking (512 tokens, 64 overlap)
│   │   ├── embed.py           # OpenAI embeddings → Qdrant upsert
│   │   └── graph_builder.py   # Neo4j graph + SEMANTICALLY_SIMILAR edges
│   ├── retrieval/
│   │   ├── vector_store.py    # Qdrant search wrapper
│   │   └── hybrid_rag.py      # Vector + graph expansion retrieval
│   ├── agents/
│   │   ├── orchestrator.py    # LangGraph state machine
│   │   ├── planner.py         # Sub-query decomposition agent
│   │   ├── critic.py          # Confidence scoring + re-plan trigger
│   │   └── base_agent.py      # Shared LLM call + retry logic
│   ├── evaluation/
│   │   ├── benchmark_suite.py # End-to-end evaluation pipeline
│   │   ├── ragas_eval.py      # RAGAS metrics wrapper
│   │   ├── llm_judge.py       # GPT-4o LLM-as-Judge
│   │   └── regression.py      # MLflow gate + threshold tracking
│   ├── finetuning/
│   │   ├── prepare_data.py    # Training data generation from papers
│   │   └── train_lora.py      # QLoRA training with PEFT
│   ├── serving/
│   │   ├── api.py             # FastAPI app + Prometheus middleware
│   │   └── vllm_server.py     # vLLM inference client
│   ├── settings.py            # pydantic-settings config
│   └── logger.py              # structlog structured logging
├── infra/
│   ├── docker/
│   │   ├── docker-compose.yml
│   │   ├── Dockerfile.api
│   │   └── Dockerfile.worker
│   ├── k8s/
│   │   ├── namespace.yaml
│   │   └── api-deployment.yaml
│   └── monitoring/
│       ├── prometheus.yml
│       └── grafana_dashboard.json
├── configs/
│   ├── config.yaml            # All non-secret configuration
│   └── model_registry.yaml
├── tests/
│   ├── unit/
│   └── integration/
├── .github/
│   └── workflows/
│       ├── ci.yml             # Lint + test on every PR
│       └── model_gate.yml     # Evaluation gate on main merge
├── Makefile
└── pyproject.toml
```

---

## Configuration

All non-secret configuration lives in `configs/config.yaml`. Secrets are loaded from `.env` via pydantic-settings and never committed.

Key options:

```yaml
pipeline:
  arxiv:
    categories: ["cs.AI", "cs.LG", "cs.CL", "cs.NE"]
    max_results: 5000

retrieval:
  vector_top_k: 5
  graph_expansion_depth: 1

agents:
  planner_model: "gpt-4o-mini"
  reasoner_model: "gpt-4o"
  confidence_threshold: 0.7
  max_iterations: 2

evaluation:
  thresholds:
    faithfulness: 0.10
    answer_relevancy: 0.70
    llm_judge_accuracy: 7.0
```

---

## CI/CD Pipeline

Every pull request runs:

1. `ruff check` — linting
2. `mypy` — type checking
3. `pytest tests/` — unit and integration tests

Every merge to `main` additionally runs:

4. `python -m src.evaluation.benchmark_suite --gate` — evaluation gate exits non-zero on threshold failure, blocking deployment.

---

## Fine-tuning (Optional)

Requires a GPU with 16GB+ VRAM.

```bash
make finetune
```

Fine-tunes Mistral-7B-Instruct-v0.2 using QLoRA (r=16, alpha=32, 4-bit NF4 quantization) on domain-adapted training data generated from the ingested paper corpus. Output saved to `models/mistral-7b-neuralgraph-lora/`.

---

## Kubernetes Deployment

```bash
kubectl apply -f infra/k8s/namespace.yaml
kubectl apply -f infra/k8s/api-deployment.yaml
```

---

## License

MIT
