"""
tests/integration/test_api.py
------------------------------
FastAPI endpointlerinin integration testleri.
TestClient kullanır — gerçek HTTP istekleri yapar ama harici servisleri mock'lar.

ÇALIŞTIRMA:
    pytest tests/integration/ -v
"""
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def mock_orchestrator():
    """ResearchOrchestrator'ı mock'lar."""
    mock = MagicMock()
    mock.run.return_value = {
        "final_answer": "Test answer about transformers.",
        "confidence": 0.85,
        "iterations": 1,
        "faithful": True,
        "retrieval_stats": {"vector_count": 5, "graph_expansion_count": 3},
    }
    return mock


@pytest.fixture
def client(mock_orchestrator):
    """FastAPI test istemcisi."""
    with patch("src.serving.api.HybridGraphRAG"), \
         patch("src.serving.api.ResearchOrchestrator", return_value=mock_orchestrator):
        import src.serving.api as api_module
        from src.serving.api import app
        api_module.orchestrator = mock_orchestrator
        with TestClient(app) as c:
            yield c


class TestHealthEndpoint:
    def test_health_ok(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"


class TestMetricsEndpoint:
    def test_metrics_returns_prometheus_format(self, client):
        response = client.get("/metrics")
        assert response.status_code == 200
        assert "neuralgraph" in response.text


class TestQueryEndpoint:
    def test_query_success(self, client, mock_orchestrator):
        response = client.post("/query", json={"question": "What is BERT?"})
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "confidence" in data
        assert data["status"] == "ok"

    def test_query_too_short(self, client):
        """Çok kısa soru reddedilmeli."""
        response = client.post("/query", json={"question": "Hi"})
        assert response.status_code == 422  # Validation error

    def test_query_mode_vector_only(self, client, mock_orchestrator):
        response = client.post(
            "/query",
            json={"question": "Explain attention mechanism", "mode": "vector_only"},
        )
        assert response.status_code == 200
        mock_orchestrator.run.assert_called_with(
            question="Explain attention mechanism",
            mode="vector_only",
        )
