"""
Evaluation runner — orchestrates the end-to-end evaluation flow.

Ties together dataset loading, scorer setup, optional predict-function
wrapping, and the call to ``mlflow.genai.evaluate``.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

import mlflow
import mlflow.genai
import pandas as pd

from src.data.dataset import build_eval_dataset
from src.scorers.builtin import get_builtin_scorers

logger = logging.getLogger(__name__)


def run_evaluation(
    data: pd.DataFrame | list[dict[str, Any]],
    scorers: list,
    predict_fn: Callable[..., Any] | None = None,
    experiment_name: str | None = None,
    model_id: str | None = None,
) -> mlflow.genai.evaluation.EvaluationResult:
    """Execute an MLflow GenAI evaluation.

    This is the main entry-point consumed by ``scripts/evaluate.py``.

    Args:
        data: Evaluation dataset — a DataFrame or list of dicts with at least
            an ``inputs`` column.
        scorers: List of ``Scorer`` instances (built-in and/or custom).
        predict_fn: Optional callable that generates model outputs for each
            input row.  Not required when ``outputs`` are already present in
            *data*.
        experiment_name: MLflow experiment name.  Defaults to
            ``"genai-evaluation"``.
        model_id: Optional model identifier to associate with the evaluation
            run.

    Returns:
        An ``EvaluationResult`` containing aggregate metrics, per-row scores,
        and the MLflow run ID.
    """
    # Normalise dataset
    df = build_eval_dataset(data)

    # Configure MLflow experiment
    experiment_name = experiment_name or "genai-evaluation"
    mlflow.set_experiment(experiment_name)
    logger.info("MLflow experiment: %s", experiment_name)

    # Validate scorer / data compatibility
    has_outputs = "outputs" in df.columns and df["outputs"].notna().any()
    if not has_outputs and predict_fn is None:
        raise ValueError(
            "Either the dataset must contain an 'outputs' column or a "
            "'predict_fn' must be provided."
        )

    logger.info(
        "Running evaluation: %d rows, %d scorers, predict_fn=%s",
        len(df),
        len(scorers),
        predict_fn is not None,
    )

    result = mlflow.genai.evaluate(
        data=df,
        scorers=scorers,
        predict_fn=predict_fn,
        model_id=model_id,
    )

    logger.info(
        "Evaluation complete — run_id=%s, metrics=%s",
        result.run_id,
        result.metrics,
    )
    return result
