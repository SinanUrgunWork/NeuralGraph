"""
src/agents/planner.py
---------------------
Planner Agent: Breaks a complex query into sub-questions.

WHY A PLANNER?
    Complex questions like "What is the attention mechanism in Transformer
    models and what are the key differences between BERT and GPT, including
    differences in their training processes?" are inadequately answered
    by a single RAG query.

    The planner decomposes this into:
    1. "How does the Transformer attention mechanism work?"
    2. "What is the difference between BERT and GPT architectures?"
    3. "How do BERT and GPT training methods differ?"

    Each sub-query goes to RAG separately → richer context.
"""
from __future__ import annotations

import json

from src.agents.base_agent import BaseAgent
from src.logger import get_logger

log = get_logger(__name__)

PLANNER_SYSTEM_PROMPT = """You are an expert AI research query planner.

Your job: Given a complex research question, decompose it into 2-4 focused
sub-queries that together cover ALL aspects of the original question.

Rules:
- Each sub-query must be self-contained and specific
- Sub-queries should NOT overlap significantly
- Return ONLY a JSON array of strings — no other text, no markdown, no explanation
- If the question is simple enough, return just 1 sub-query (the original)

Example input: "How does BERT differ from GPT in terms of architecture and training?"
Example output: ["What is the BERT architecture and its key components?", "What is the GPT architecture and its key components?", "How do BERT and GPT training objectives differ?"]
"""


class PlannerAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            model="gpt-4o-mini",
            system_prompt=PLANNER_SYSTEM_PROMPT,
            temperature=0.0,
        )

    def plan(self, question: str) -> list[str]:
        """
        Breaks the question into sub-questions.

        Returns:
            List of sub-queries. On error, returns the original question as a single-element list.
        """
        result = self.call(question)
        log.info("planner_raw_output", output=result[:200])

        try:
            # LLM sometimes wraps output in ```json ... ``` — strip it
            cleaned = result.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("```")[1]
                if cleaned.startswith("json"):
                    cleaned = cleaned[4:]
                cleaned = cleaned.strip()

            sub_queries = json.loads(cleaned)

            if not isinstance(sub_queries, list):
                raise ValueError("Output is not a list")
            if not all(isinstance(q, str) for q in sub_queries):
                raise ValueError("All elements must be strings")

            log.info("planner_success", sub_query_count=len(sub_queries))
            return sub_queries

        except Exception as e:
            log.warning("planner_parse_failed", error=str(e), fallback=question)
            return [question]  # Fallback: use the original question
