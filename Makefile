# NeuralGraph Makefile
# Usage: make <target>
# Example: make ingest, make evaluate, make serve

.PHONY: help install ingest chunk embed build-graph evaluate serve \
        infra-up infra-down infra-ps finetune-data finetune \
        lint test clean

# ── Help ─────────────────────────────────────────────────────────

help:
	@echo ""
	@echo "NeuralGraph — Commands:"
	@echo "────────────────────────────────────────────────────────"
	@echo "  Setup:"
	@echo "    make install          Install Python dependencies"
	@echo ""
	@echo "  Infrastructure:"
	@echo "    make infra-up         Start Docker services"
	@echo "    make infra-down       Stop Docker services"
	@echo "    make infra-ps         Show service statuses"
	@echo ""
	@echo "  Pipeline:"
	@echo "    make ingest           Fetch papers from ArXiv"
	@echo "    make chunk            Chunk papers"
	@echo "    make embed            Upload chunks to Qdrant"
	@echo "    make build-graph      Build Neo4j graph"
	@echo "    make pipeline         ingest + chunk + embed + build-graph"
	@echo ""
	@echo "  Evaluation:"
	@echo "    make evaluate         Full evaluation suite"
	@echo "    make evaluate-gate    CI/CD gate mode (exit 1 on failure)"
	@echo ""
	@echo "  Fine-tuning:"
	@echo "    make finetune-data    Prepare fine-tuning dataset"
	@echo "    make finetune         QLoRA training (requires GPU)"
	@echo ""
	@echo "  Serving:"
	@echo "    make serve            Start the API server"
	@echo "    make serve-prod       Production mode (2 workers)"
	@echo ""
	@echo "  Development:"
	@echo "    make lint             Code quality check"
	@echo "    make test             Run tests"
	@echo "    make clean            Remove temporary files"
	@echo ""

# ── Setup ────────────────────────────────────────────────────────

install:
	pip install --upgrade pip
	pip install -e ".[dev]"
	@echo "Installation complete."

# ── Infrastructure ────────────────────────────────────────────────

infra-up:
	docker compose -f infra/docker/docker-compose.yml up -d
	@echo "Starting services..."
	@echo "  Neo4j Browser: http://localhost:7474"
	@echo "  Qdrant:        http://localhost:6333/dashboard"
	@echo "  MLflow:        http://localhost:5000"
	@echo "  Prometheus:    http://localhost:9090"
	@echo "  Grafana:       http://localhost:3000 (admin/admin)"

infra-down:
	docker compose -f infra/docker/docker-compose.yml down

infra-ps:
	docker compose -f infra/docker/docker-compose.yml ps

infra-logs:
	docker compose -f infra/docker/docker-compose.yml logs -f

# ── Pipeline ─────────────────────────────────────────────────────

ingest:
	python -m src.pipeline.ingest

chunk:
	python -m src.pipeline.chunk

embed:
	python -m src.pipeline.embed

build-graph:
	python -m src.pipeline.graph_builder

pipeline: ingest chunk embed build-graph
	@echo "Pipeline complete."

# ── Evaluation ───────────────────────────────────────────────────

evaluate:
	python -m src.evaluation.benchmark_suite

evaluate-gate:
	python -m src.evaluation.benchmark_suite --gate

# ── Fine-tuning ──────────────────────────────────────────────────

finetune-data:
	python -m src.finetuning.prepare_data

finetune:
	python -m src.finetuning.train_lora

# ── Serving ──────────────────────────────────────────────────────

serve:
	uvicorn src.serving.api:app \
		--host 0.0.0.0 \
		--port 8000 \
		--reload \
		--log-level info

serve-prod:
	uvicorn src.serving.api:app \
		--host 0.0.0.0 \
		--port 8000 \
		--workers 2 \
		--log-level info

# ── Development ───────────────────────────────────────────────────

lint:
	ruff check src/ tests/
	mypy src/ --ignore-missing-imports

lint-fix:
	ruff check --fix src/ tests/

test:
	pytest tests/ -v --cov=src --cov-report=term-missing

test-unit:
	pytest tests/unit/ -v

test-integration:
	pytest tests/integration/ -v

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .ruff_cache .mypy_cache .pytest_cache
	@echo "Cleanup complete."
