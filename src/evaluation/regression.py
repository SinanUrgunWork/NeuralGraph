"""
src/evaluation/regression.py
-----------------------------
MLflow-based model regression tracking and CI/CD gate.

WHAT IT DOES:
    1. Logs each evaluation run to MLflow
    2. Compares against predefined threshold values
    3. Returns True (PASSED) if all thresholds are met, False (FAILED) otherwise
    4. FAILED → CI/CD pipeline fails → cannot merge to main branch

CI/CD INTEGRATION:
    GitHub Actions → python -m src.evaluation.benchmark_suite --gate
    Script exit code 0 = PASSED = GitHub Actions green tick
    Script exit code 1 = FAILED = GitHub Actions red X
"""
from __future__ import annotations

import sys
from datetime import datetime

import mlflow

from src.logger import get_logger
from src.settings import load_config, settings

log = get_logger(__name__)

# Default thresholds — can be overridden in config.yaml
DEFAULT_THRESHOLDS = {
    "faithfulness": 0.75,
    "answer_relevancy": 0.70,
    "context_precision": 0.65,
    "context_recall": 0.60,
    "llm_judge_accuracy": 7.0,
}


class RegressionTracker:
    """
    Logs evaluation metrics to MLflow and checks thresholds.

    MLFLOW CONCEPTS:
        - Experiment: A project or task group (e.g., "neuralgraph_evaluation")
        - Run: A single evaluation execution
        - Params: Fixed values (model name, date)
        - Metrics: Measured numerical values (faithfulness, latency)
        - Tags: Labels (status: PASSED/FAILED)
        - Artifacts: Files (eval_results.json, failures.txt)
    """

    def __init__(
        self,
        tracking_uri: str | None = None,
        experiment_name: str = "neuralgraph_evaluation",
    ):
        mlflow.set_tracking_uri(tracking_uri or settings.mlflow_tracking_uri)
        mlflow.set_experiment(experiment_name)

        config = load_config()
        self.thresholds = config.get("evaluation", {}).get("thresholds", DEFAULT_THRESHOLDS)
        log.info("regression_tracker_init", thresholds=self.thresholds)

    def log_and_gate(
        self,
        metrics: dict,
        model_name: str = "neuralgraph",
        extra_params: dict | None = None,
    ) -> bool:
        """
        Logs metrics to MLflow and performs threshold checks.

        Args:
            metrics: {"faithfulness": 0.79, "answer_relevancy": 0.81, ...}
            model_name: Used to name the run
            extra_params: Additional parameters (n_samples, retrieval_mode, etc.)

        Returns:
            True = PASSED (all thresholds met)
            False = FAILED (at least one threshold not met)
        """
        run_name = f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        with mlflow.start_run(run_name=run_name):
            # Params: fixed information
            params = {
                "model": model_name,
                "timestamp": datetime.now().isoformat(),
                "n_thresholds": len(self.thresholds),
            }
            if extra_params:
                params.update(extra_params)
            mlflow.log_params(params)

            # Metrics: measured values
            mlflow.log_metrics(metrics)

            # Threshold checks
            failures = []
            for metric_name, threshold in self.thresholds.items():
                if metric_name in metrics:
                    value = metrics[metric_name]
                    if value < threshold:
                        failures.append(
                            f"FAIL: {metric_name} = {value:.4f} < threshold {threshold}"
                        )
                        log.warning(
                            "threshold_failed",
                            metric=metric_name,
                            value=value,
                            threshold=threshold,
                        )

            if failures:
                mlflow.set_tag("status", "FAILED")
                mlflow.set_tag("failure_count", str(len(failures)))
                failure_text = "\n".join(failures)
                mlflow.log_text(failure_text, "failures.txt")
                log.error(
                    "regression_detected",
                    failure_count=len(failures),
                    failures=failures,
                )
                return False
            else:
                mlflow.set_tag("status", "PASSED")
                log.info("all_thresholds_passed", metrics=metrics)
                return True

    def get_best_run(self) -> dict | None:
        """
        Returns the PASSED run with the highest faithfulness score from MLflow.
        Used for baseline comparison.
        """
        runs = mlflow.search_runs(
            filter_string="tags.status = 'PASSED'",
            order_by=["metrics.faithfulness DESC"],
            max_results=1,
        )
        if runs.empty:
            return None
        return runs.iloc[0].to_dict()


def run_gate(metrics: dict, model_name: str = "neuralgraph") -> None:
    """
    Command-line entry point for CI/CD.
    Exit code 0 = PASSED, 1 = FAILED
    """
    tracker = RegressionTracker()
    passed = tracker.log_and_gate(metrics, model_name=model_name)

    if not passed:
        log.error("ci_gate_failed", model=model_name)
        sys.exit(1)  # GitHub Actions red X

    log.info("ci_gate_passed", model=model_name)
    sys.exit(0)  # GitHub Actions green tick
