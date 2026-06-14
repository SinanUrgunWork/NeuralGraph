"""
src/serving/api.py
------------------
Production FastAPI application.

ENDPOINTS:
    POST /query     → Ask a question, get an answer
    GET  /health    → System health check
    GET  /metrics   → Prometheus metrics
    GET  /info      → System information

FEATURES:
    - Latency and request count tracking with Prometheus
    - Structured logging (JSON)
    - Rate limiting (optional)
    - CORS support
    - Graceful shutdown

USAGE:
    uvicorn src.serving.api:app --host 0.0.0.0 --port 8000 --reload
    make serve
"""
from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field
from starlette.responses import Response

from src.agents.orchestrator import ResearchOrchestrator
from src.logger import get_logger, setup_logging
from src.retrieval.hybrid_rag import HybridGraphRAG
from src.settings import load_config, settings

log = get_logger(__name__)

# ── Prometheus Metrics ────────────────────────────────────────────────────────
# Counter: only increases, never decreases
# Histogram: tracks distribution of values (ideal for latency)

REQUEST_COUNT = Counter(
    "neuralgraph_requests_total",
    "Total number of requests",
    ["endpoint", "status", "method"],
)

REQUEST_LATENCY = Histogram(
    "neuralgraph_request_latency_seconds",
    "Request processing time",
    ["endpoint"],
    buckets=(0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)

TOKEN_USAGE = Counter(
    "neuralgraph_tokens_total",
    "Total token usage",
    ["model"],
)

ACTIVE_REQUESTS = Counter(
    "neuralgraph_active_requests",
    "Number of currently active requests",
)


# ── Global Objects ────────────────────────────────────────────────────────────
# Created once at startup, shared across all requests

orchestrator: ResearchOrchestrator | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan: startup and shutdown hooks.
    Startup: create heavy objects (orchestrator, DB connections) once
    Shutdown: clean up connections
    """
    global orchestrator

    setup_logging(settings.log_level)
    log.info("api_startup_begin")

    try:
        rag = HybridGraphRAG()
        orchestrator = ResearchOrchestrator(rag=rag)
        log.info("orchestrator_ready")
    except Exception as e:
        log.error("orchestrator_init_failed", error=str(e))
        raise

    log.info("api_startup_complete", host=settings.api_host, port=settings.api_port)

    yield  # Application runs here

    # Shutdown: cleanup
    log.info("api_shutdown")
    if orchestrator and orchestrator.rag.gb:
        orchestrator.rag.gb.close()


# ── FastAPI App ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="NeuralGraph API",
    description="Hybrid Graph-RAG + Multi-Agent AI Research System",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",       # Swagger UI: http://localhost:8000/docs
    redoc_url="/redoc",     # ReDoc UI: http://localhost:8000/redoc
)

# CORS: allow access from different domains
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # In production, list specific domains
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Middleware ────────────────────────────────────────────────────────────────

@app.middleware("http")
async def track_requests(request: Request, call_next):
    """
    Records each HTTP request to Prometheus.
    Tracks latency, endpoint, and status code.
    """
    start_time = time.time()
    endpoint = request.url.path
    method = request.method

    try:
        response = await call_next(request)
        status = "success" if response.status_code < 400 else "error"
    except Exception:
        status = "error"
        raise
    finally:
        latency = time.time() - start_time
        REQUEST_LATENCY.labels(endpoint=endpoint).observe(latency)
        REQUEST_COUNT.labels(endpoint=endpoint, status=status, method=method).inc()

    return response


# ── Request/Response Models ───────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=5, max_length=2000, description="Research question")
    mode: str = Field("hybrid", description="'hybrid' or 'vector_only'")


class QueryResponse(BaseModel):
    answer: str
    confidence: float
    iterations: int
    retrieval_stats: dict
    latency_ms: float
    status: str = "ok"


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/query", response_model=QueryResponse)
async def query(body: QueryRequest):
    """
    Main question-answering endpoint.

    REQUEST:
        {"question": "How does Transformer attention work?", "mode": "hybrid"}

    RESPONSE:
        {"answer": "...", "confidence": 0.85, "iterations": 1, ...}
    """
    if orchestrator is None:
        raise HTTPException(status_code=503, detail="Orchestrator not ready")

    log.info("query_received", question=body.question[:80], mode=body.mode)
    start = time.time()

    try:
        result = orchestrator.run(question=body.question, mode=body.mode)
        latency_ms = (time.time() - start) * 1000

        log.info(
            "query_success",
            confidence=result["confidence"],
            latency_ms=round(latency_ms, 1),
        )

        return QueryResponse(
            answer=result["final_answer"],
            confidence=result["confidence"],
            iterations=result["iterations"],
            retrieval_stats=result["retrieval_stats"],
            latency_ms=round(latency_ms, 1),
        )

    except Exception as e:
        log.error("query_error", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health():
    """
    For Kubernetes liveness/readiness probes.
    Used for container monitoring and load balancer health checks.
    """
    if orchestrator is None:
        raise HTTPException(status_code=503, detail="Not ready")
    return {
        "status": "ok",
        "version": "1.0.0",
        "orchestrator": "ready",
    }


@app.get("/metrics")
def metrics():
    """
    Prometheus scrape endpoint.
    Prometheus visits here every 15 seconds to collect metrics.
    """
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


@app.get("/info")
async def info():
    """System configuration — for debugging."""
    config = load_config()
    return {
        "version": "1.0.0",
        "retrieval_mode": "hybrid_graph_rag",
        "vector_top_k": config["retrieval"]["vector_top_k"],
        "graph_depth": config["retrieval"]["graph_expansion_depth"],
        "reasoner_model": config["agents"]["reasoner_model"],
        "max_iterations": config["agents"]["max_iterations"],
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.serving.api:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,          # Development mode: auto-restart on code changes
        log_level="info",
    )
