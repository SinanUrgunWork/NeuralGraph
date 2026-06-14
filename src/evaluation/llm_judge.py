"""
src/evaluation/llm_judge.py
----------------------------
LLM-as-Judge: Answer quality evaluation using GPT-4o.

RAGAS and LLM Judge are used together:
    RAGAS → semantic/structural metrics (automated, reliable)
    LLM Judge → holistic evaluation closer to human judgment

LLM JUDGE CRITERIA:
    accuracy (0-10): Is the answer factually correct?
    completeness (0-10): Are all dimensions of the question covered?
    clarity (0-10): Is the answer clear and easy to understand?
"""
from __future__ import annotations

import json

from openai import OpenAI

from src.logger import get_logger
from src.settings import settings

log = get_logger(__name__)

JUDGE_SYSTEM_PROMPT = """You are an expert evaluator for AI research assistant systems.

Score the given answer on these three criteria:
- accuracy (0-10): Is the answer factually correct based on the provided context?
- completeness (0-10): Does it cover all aspects of the question?
- clarity (0-10): Is it clearly written and easy to understand?

Return ONLY valid JSON — no other text, no markdown:
{"accuracy": 8, "completeness": 7, "clarity": 9, "reasoning": "Brief explanation of scores"}
"""


class LLMJudge:
    """GPT-4o based answer quality evaluator."""

    def __init__(self, model: str = "gpt-4o"):
        self.model = model
        self.client = OpenAI(api_key=settings.openai_api_key)

    def score(
        self,
        question: str,
        answer: str,
        context: str,
        reference: str = "",
    ) -> dict:
        """
        Evaluates a single answer.

        Args:
            question: The user's question
            answer: The answer to evaluate
            context: Context excerpt from RAG
            reference: Reference answer (if available, used for comparison)

        Returns:
            {"accuracy": 8, "completeness": 7, "clarity": 9, "reasoning": "..."}
        """
        prompt_parts = [
            f"Question: {question}",
            f"Context (excerpt): {context[:1500]}",
            f"Answer to evaluate: {answer}",
        ]
        if reference:
            prompt_parts.append(f"Reference answer: {reference}")

        prompt = "\n\n".join(prompt_parts)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
        )

        raw = response.choices[0].message.content or ""

        try:
            # Strip markdown code block if present
            cleaned = raw.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("```")[1]
                if cleaned.startswith("json"):
                    cleaned = cleaned[4:]

            result = json.loads(cleaned)
            log.info(
                "llm_judge_score",
                accuracy=result.get("accuracy"),
                completeness=result.get("completeness"),
                clarity=result.get("clarity"),
            )
            return result
        except Exception as e:
            log.warning("llm_judge_parse_error", error=str(e))
            return {
                "accuracy": 0,
                "completeness": 0,
                "clarity": 0,
                "reasoning": f"parse_error: {str(e)}",
            }

    def batch_score(
        self,
        items: list[dict],
    ) -> list[dict]:
        """
        Evaluates multiple answers.

        Args:
            items: [{"question": ..., "answer": ..., "context": ..., "reference": ...}, ...]

        Returns:
            List of score dicts, one per item
        """
        results = []
        for i, item in enumerate(items):
            log.info("batch_judge_progress", current=i + 1, total=len(items))
            score = self.score(
                question=item["question"],
                answer=item["answer"],
                context=item.get("context", ""),
                reference=item.get("reference", ""),
            )
            results.append(score)
        return results

    def aggregate_scores(self, scores: list[dict]) -> dict:
        """Reduces a list of scores to their averages."""
        if not scores:
            return {}

        metrics = ["accuracy", "completeness", "clarity"]
        return {
            metric: round(
                sum(s.get(metric, 0) for s in scores) / len(scores),
                2,
            )
            for metric in metrics
        }
