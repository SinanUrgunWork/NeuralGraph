"""
tests/unit/test_agents.py
--------------------------
Agent modüllerinin birim testleri.
OpenAI API mock'lanır — gerçek çağrı yapılmaz.
"""
import json
from unittest.mock import MagicMock, patch

import pytest

from src.agents.planner import PlannerAgent
from src.agents.critic import CriticAgent


class TestPlannerAgent:
    """PlannerAgent birim testleri."""

    @patch("src.agents.planner.OpenAI")
    def test_plan_returns_list(self, mock_openai):
        """plan() her zaman list döndürmeli."""
        mock_response = MagicMock()
        mock_response.choices[0].message.content = '["sub-query 1", "sub-query 2"]'
        mock_openai.return_value.chat.completions.create.return_value = mock_response

        planner = PlannerAgent()
        result = planner.plan("Complex AI question?")

        assert isinstance(result, list)
        assert len(result) >= 1

    @patch("src.agents.planner.OpenAI")
    def test_plan_fallback_on_invalid_json(self, mock_openai):
        """Geçersiz JSON durumunda orijinal soru döndürülmeli."""
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "not valid json"
        mock_openai.return_value.chat.completions.create.return_value = mock_response

        planner = PlannerAgent()
        question = "What is BERT?"
        result = planner.plan(question)

        assert result == [question]


class TestCriticAgent:
    """CriticAgent birim testleri."""

    @patch("src.agents.critic.OpenAI")
    def test_critique_returns_dict(self, mock_openai):
        """critique() dict döndürmeli."""
        mock_response = MagicMock()
        mock_response.choices[0].message.content = json.dumps({
            "faithful": True,
            "complete": True,
            "confidence": 0.85,
            "issues": "none",
        })
        mock_openai.return_value.chat.completions.create.return_value = mock_response

        critic = CriticAgent()
        result = critic.critique("Question?", "Context", "Answer")

        assert "faithful" in result
        assert "confidence" in result
        assert 0.0 <= result["confidence"] <= 1.0

    @patch("src.agents.critic.OpenAI")
    def test_critique_parse_error_fallback(self, mock_openai):
        """Parse hatasında güvenli varsayılanlar döndürülmeli."""
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "invalid"
        mock_openai.return_value.chat.completions.create.return_value = mock_response

        critic = CriticAgent()
        result = critic.critique("Q", "C", "A")

        # Hata olsa bile dict dönmeli
        assert isinstance(result, dict)
        assert "confidence" in result
