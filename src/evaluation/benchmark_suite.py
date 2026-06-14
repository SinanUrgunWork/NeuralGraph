"""
src/evaluation/benchmark_suite.py
-----------------------------------
Full evaluation pipeline: generate benchmark → run → RAGAS → LLM Judge → MLflow gate.

USAGE:
    # Normal evaluation (save results)
    python -m src.evaluation.benchmark_suite

    # CI/CD gate mode (exit code 1 on failure)
    python -m src.evaluation.benchmark_suite --gate

    # Via Make
    make evaluate
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mlflow
from openai import OpenAI

from src.agents.orchestrator import ResearchOrchestrator
from src.evaluation.llm_judge import LLMJudge
from src.evaluation.ragas_eval import RAGASEvaluator
from src.evaluation.regression import RegressionTracker
from src.logger import get_logger, setup_logging
from src.settings import load_config, settings

log = get_logger(__name__)


def generate_benchmark_dataset(
    papers_path: str = "data/raw/papers.jsonl",
    n_questions: int = 100,
    output_path: str = "data/benchmark_qa.json",
) -> list[dict]:
    """
    Generates question-answer pairs from papers using GPT-4o-mini.

    For each paper:
        Input: Title + Abstract
        Output: {"question": "...", "answer": "..."}

    The generated data is used as "ground truth" in the benchmark test.

    Args:
        papers_path: Raw paper JSONL file
        n_questions: How many questions to generate
        output_path: Output JSON file

    Returns:
        List of QA pairs
    """
    output_file = Path(output_path)
    if output_file.exists():
        log.info("benchmark_dataset_exists", path=str(output_file))
        with open(output_file, encoding="utf-8") as f:
            return json.load(f)

    client = OpenAI(api_key=settings.openai_api_key)
    papers = []
    with open(papers_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                papers.append(json.loads(line))

    papers_sample = papers[:n_questions]
    log.info("generating_benchmark", n_papers=len(papers_sample))

    qa_pairs = []
    for i, paper in enumerate(papers_sample):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Generate 1 specific, answerable question and its detailed answer "
                            "based on this research paper abstract. "
                            "Return ONLY valid JSON: {\"question\": \"...\", \"answer\": \"...\"}"
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Title: {paper['title']}\nAbstract: {paper['abstract']}",
                    },
                ],
                temperature=0.7,
                max_tokens=400,
            )

            raw = response.choices[0].message.content or ""
            qa = json.loads(raw)
            qa["arxiv_id"] = paper["arxiv_id"]
            qa["title"] = paper["title"]
            qa_pairs.append(qa)

        except Exception as e:
            log.warning("qa_generation_error", paper_id=paper.get("arxiv_id"), error=str(e))
            continue

        if (i + 1) % 10 == 0:
            log.info("qa_generation_progress", done=i + 1, total=len(papers_sample))

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(qa_pairs, f, ensure_ascii=False, indent=2)

    log.info("benchmark_dataset_created", count=len(qa_pairs), path=str(output_file))
    return qa_pairs


def run_full_evaluation(
    benchmark_data: list[dict],
    orchestrator: ResearchOrchestrator,
    mode: str = "hybrid",
) -> dict:
    """
    Runs a full evaluation over the benchmark dataset.

    Returns:
        {
            "ragas": {"faithfulness": ..., "answer_relevancy": ..., ...},
            "llm_judge": {"accuracy": ..., "completeness": ..., "clarity": ...},
            "latency": {"mean_s": ..., "p95_s": ...},
        }
    """
    questions, answers, contexts, ground_truths = [], [], [], []
    latencies = []
    judge_items = []

    log.info("full_evaluation_start", n_questions=len(benchmark_data), mode=mode)

    for item in benchmark_data:
        start = time.time()
        result = orchestrator.run(item["question"], mode=mode)
        latency = time.time() - start

        questions.append(item["question"])
        answers.append(result["final_answer"])
        contexts.append([result.get("retrieved_context", "")[:1000]])
        ground_truths.append(item.get("answer", ""))
        latencies.append(latency)
        judge_items.append({
            "question": item["question"],
            "answer": result["final_answer"],
            "context": result.get("retrieved_context", "")[:500],
            "reference": item.get("answer", ""),
        })

    # RAGAS
    evaluator = RAGASEvaluator()
    ragas_scores, _ = evaluator.evaluate(questions, answers, contexts, ground_truths)

    # LLM Judge
    judge = LLMJudge()
    judge_scores_list = judge.batch_score(judge_items)
    judge_scores = judge.aggregate_scores(judge_scores_list)

    # Latency statistics
    import numpy as np
    latency_stats = {
        "mean_s": round(float(np.mean(latencies)), 3),
        "p50_s": round(float(np.percentile(latencies, 50)), 3),
        "p95_s": round(float(np.percentile(latencies, 95)), 3),
    }

    # Combined metrics (flat dict for MLflow)
    combined_metrics = {
        **ragas_scores,
        "llm_judge_accuracy": judge_scores.get("accuracy", 0),       # 0-10 scale, threshold 7.0
        "llm_judge_completeness": judge_scores.get("completeness", 0),
        "llm_judge_clarity": judge_scores.get("clarity", 0),
        "mean_latency_s": latency_stats["mean_s"],
        "p95_latency_s": latency_stats["p95_s"],
    }

    return {
        "ragas": ragas_scores,
        "llm_judge": judge_scores,
        "latency": latency_stats,
        "combined_metrics": combined_metrics,
    }


def main():
    parser = argparse.ArgumentParser(description="NeuralGraph Evaluation Suite")
    parser.add_argument("--gate", action="store_true", help="CI/CD gate mode: exit 1 on failure")
    parser.add_argument("--mode", default="hybrid", choices=["hybrid", "vector_only"])
    parser.add_argument("--n-questions", type=int, default=None)
    args = parser.parse_args()

    setup_logging()
    config = load_config()
    n_q = args.n_questions or config["evaluation"]["benchmark"]["n_questions"]

    # 1. Benchmark dataset
    benchmark_data = generate_benchmark_dataset(n_questions=n_q)

    # 2. Start orchestrator
    orchestrator = ResearchOrchestrator()

    # 3. Evaluation
    results = run_full_evaluation(benchmark_data, orchestrator, mode=args.mode)
    metrics = results["combined_metrics"]

    log.info("evaluation_results", **results["ragas"], **results["llm_judge"])

    # 4. Log to MLflow + gate
    tracker = RegressionTracker()
    passed = tracker.log_and_gate(
        metrics=metrics,
        model_name="neuralgraph",
        extra_params={"mode": args.mode, "n_questions": len(benchmark_data)},
    )

    # 5. Write results to disk
    output = Path("eval_results.json")
    with open(output, "w") as f:
        json.dump(results, f, indent=2)
    log.info("eval_results_saved", path=str(output))

    # 6. CI/CD gate
    if args.gate and not passed:
        log.error("evaluation_gate_failed")
        sys.exit(1)

    log.info("evaluation_complete", passed=passed)


if __name__ == "__main__":
    main()
