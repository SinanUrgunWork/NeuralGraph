"""
src/evaluation/ragas_eval.py
-----------------------------
RAG system evaluation using the RAGAS framework.

RAGAS METRICS:
    1. faithfulness: Is the answer supported by the context?
       High = model stays faithful to context (low hallucination)
       Low = model fabricated knowledge

    2. answer_relevancy: How relevant is the answer to the question?
       High = direct and focused answer
       Low = off-topic or vague answer

    3. context_precision: What fraction of the retrieved context was actually used?
       High = retrieval is precise (no irrelevant content)
       Low = too many irrelevant chunks were retrieved

    4. context_recall: How much of the information needed for a correct answer was retrieved?
       High = retrieval is comprehensive (no missing information)
       Low = important information was not retrieved

ALL ARE 0-1, WITH 1 BEING THE BEST.
"""
from __future__ import annotations

import os
import sys
from types import ModuleType

# ragas tries to import langchain_community.chat_models.vertexai,
# but newer versions of langchain_community have removed this module.
# We fix this by injecting a stub module.
if "langchain_community.chat_models.vertexai" not in sys.modules:
    _stub = ModuleType("langchain_community.chat_models.vertexai")

    class _ChatVertexAI:  # noqa: D101
        pass

    _stub.ChatVertexAI = _ChatVertexAI  # type: ignore[attr-defined]
    sys.modules["langchain_community.chat_models.vertexai"] = _stub

import pandas as pd
from datasets import Dataset
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from src.logger import get_logger
from src.settings import settings

log = get_logger(__name__)


class RAGASEvaluator:
    """
    Automated evaluation based on RAGAS.

    USAGE:
        evaluator = RAGASEvaluator()
        scores = evaluator.evaluate(
            questions=["What is BERT?", ...],
            answers=["BERT is a Transformer model...", ...],
            contexts=[["context1_chunk1", "context1_chunk2"], ...],
            ground_truths=["Reference answer 1", ...],
        )
    """

    def __init__(self):
        # RAGAS reads the OpenAI API key from an environment variable
        os.environ["OPENAI_API_KEY"] = settings.openai_api_key

        # Explicit LLM with max_tokens=4096 to prevent InstructorRetryException.
        # RAGAS's default low token limit causes incomplete JSON on long contexts.
        self._llm = LangchainLLMWrapper(
            ChatOpenAI(
                model="gpt-4o-mini",
                max_tokens=4096,
                openai_api_key=settings.openai_api_key,
            )
        )

        # Explicit embeddings wrapper: in newer langchain, OpenAIEmbeddings.embed_query
        # cannot be found directly by RAGAS. LangchainEmbeddingsWrapper provides the
        # correct interface → answer_relevancy does not return NaN.
        self._embeddings = LangchainEmbeddingsWrapper(
            OpenAIEmbeddings(
                model="text-embedding-3-small",
                openai_api_key=settings.openai_api_key,
            )
        )

    def evaluate(
        self,
        questions: list[str],
        answers: list[str],
        contexts: list[list[str]],    # list of context chunks per question
        ground_truths: list[str],
    ) -> dict:
        """
        Runs RAGAS evaluation.

        Args:
            questions: List of questions
            answers: System answers (produced by our system)
            contexts: Context chunks used for each question
                      [[chunk1, chunk2], [chunk1], ...]
            ground_truths: Reference (correct) answers

        Returns:
            {"faithfulness": 0.79, "answer_relevancy": 0.81, ...}
        """
        if not (len(questions) == len(answers) == len(contexts) == len(ground_truths)):
            raise ValueError("All lists must have the same length")

        log.info("ragas_eval_start", n_samples=len(questions))

        # RAGAS expects HuggingFace Dataset format
        dataset = Dataset.from_dict({
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        })

        # If no llm parameter is given, RAGAS uses its own default LLM.
        # Passing an explicit LLM wrapper breaks faithfulness calculation (produces NaN).
        # Only the embeddings wrapper is passed → answer_relevancy works correctly.
        result = evaluate(
            dataset=dataset,
            metrics=[
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall,
            ],
            embeddings=self._embeddings,
        )

        df = result.to_pandas()

        summary = {
            "faithfulness": float(df["faithfulness"].mean()),
            "answer_relevancy": float(df["answer_relevancy"].mean()),
            "context_precision": float(df["context_precision"].mean()),
            "context_recall": float(df["context_recall"].mean()),
            "n_samples": len(questions),
        }

        log.info("ragas_eval_complete", scores=summary)
        return summary, df

    def compare_modes(
        self,
        orchestrator,
        benchmark_data: list[dict],
    ) -> dict:
        """
        Compares Hybrid RAG vs Naive RAG (vector_only).

        Args:
            orchestrator: ResearchOrchestrator instance
            benchmark_data: [{"question": ..., "answer": ...}, ...]

        Returns:
            {"hybrid": {...scores...}, "vector_only": {...scores...}}
        """
        results = {}

        for mode in ["hybrid", "vector_only"]:
            log.info("comparing_mode", mode=mode)
            questions, answers, contexts, ground_truths = [], [], [], []

            for item in benchmark_data:
                out = orchestrator.run(item["question"], mode=mode)
                questions.append(item["question"])
                answers.append(out["final_answer"])
                # Extract context from retrieval_result
                contexts.append([out.get("retrieved_context", "")[:500]])
                ground_truths.append(item.get("answer", ""))

            scores, _ = self.evaluate(questions, answers, contexts, ground_truths)
            results[mode] = scores

        # Calculate improvement
        if "hybrid" in results and "vector_only" in results:
            results["improvement"] = {
                metric: round(
                    (results["hybrid"][metric] - results["vector_only"][metric])
                    / max(results["vector_only"][metric], 0.001) * 100,
                    1,
                )
                for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
            }

        return results
