"""
src/agents/critic.py
---------------------
Critic Agent: Validates the generated answer.

RESPONSIBILITIES:
    1. Faithfulness: Does the answer come from the context, or is it hallucinated?
    2. Completeness: Are all aspects of the question addressed?
    3. Confidence: A confidence score between 0.0 and 1.0

ON LOW CONFIDENCE:
    The orchestrator makes a "retry" decision →
    The retriever runs again → The reasoner generates a new answer
    (maximum 2 iterations)
"""
from __future__ import annotations

import json

from src.agents.base_agent import BaseAgent
from src.logger import get_logger

log = get_logger(__name__)

CRITIC_SYSTEM_PROMPT = """You are a critical quality reviewer for AI-generated research answers.

Given a question, a context (source documents), and a draft answer, evaluate:

1. faithful (true/false): Is the answer supported by the context? No hallucinations?
2. complete (true/false): Does the answer address ALL aspects of the question?
3. confidence (0.0-1.0): Overall quality score
4. issues (string): Brief description of problems found, or "none" if none

Return ONLY valid JSON — no other text:
{"faithful": true, "complete": false, "confidence": 0.65, "issues": "Missing comparison between BERT and GPT training objectives"}
"""


class CriticAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            model="gpt-4o-mini",
            system_prompt=CRITIC_SYSTEM_PROMPT,
            temperature=0.0,
        )

    def critique(
        self,
        question: str,
        context: str,
        answer: str,
    ) -> dict:
        """
        Evaluates the answer.

        Returns:
            {
                "faithful": bool,
                "complete": bool,
                "confidence": float,
                "issues": str,
            }
        """
        # Truncate context if too long (API token limit)
        context_excerpt = context[:2000]

        prompt = (
            f"Question: {question}\n\n"
            f"Context (excerpt): {context_excerpt}\n\n"
            f"Draft answer: {answer}"
        )

        result = self.call(prompt)
        log.info("critic_raw_output", output=result[:200])

        try:
            cleaned = result.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("```")[1]
                if cleaned.startswith("json"):
                    cleaned = cleaned[4:]

            critique = json.loads(cleaned)
            log.info(
                "critic_result",
                faithful=critique.get("faithful"),
                complete=critique.get("complete"),
                confidence=critique.get("confidence"),
            )
            return critique

        except Exception as e:
            log.warning("critic_parse_failed", error=str(e))
            # Parse error → conservative default
            return {
                "faithful": True,
                "complete": True,
                "confidence": 0.5,
                "issues": f"parse_error: {str(e)}",
            }
