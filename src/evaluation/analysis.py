"""
Result analysis and export utilities.

Provides helpers for inspecting ``EvaluationResult`` objects, printing
human-readable summaries, and writing results to disk.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


def summarize_results(result: Any) -> dict[str, Any]:
    """Build a human-readable summary of an ``EvaluationResult``.

    Args:
        result: An ``mlflow.genai.evaluation.EvaluationResult``.

    Returns:
        Dictionary with ``run_id``, ``metrics``, and row-level statistics.
    """
    summary: dict[str, Any] = {
        "run_id": result.run_id,
        "metrics": result.metrics,
    }

    if result.result_df is not None:
        summary["num_rows"] = len(result.result_df)
        summary["columns"] = list(result.result_df.columns)

    return summary


def print_summary(result: Any) -> None:
    """Print a formatted evaluation summary to stdout.

    Args:
        result: An ``mlflow.genai.evaluation.EvaluationResult``.
    """
    summary = summarize_results(result)
    print("\n" + "=" * 60)
    print("  Evaluation Summary")
    print("=" * 60)
    print(f"  Run ID : {summary['run_id']}")
    print(f"  Rows   : {summary.get('num_rows', 'N/A')}")
    print()
    print("  Metrics:")
    for metric, value in sorted(summary["metrics"].items()):
        print(f"    {metric:40s} = {value}")
    print("=" * 60 + "\n")


def export_results(
    result: Any,
    output_dir: str | Path,
    *,
    formats: list[str] | None = None,
) -> list[Path]:
    """Export evaluation results to disk.

    Args:
        result: An ``mlflow.genai.evaluation.EvaluationResult``.
        output_dir: Directory to write output files into.
        formats: List of output formats.  Supported values are ``"csv"``,
            ``"json"``, and ``"parquet"``.  Defaults to ``["csv", "json"]``.

    Returns:
        List of ``Path`` objects for each written file.
    """
    formats = formats or ["csv", "json"]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []

    # Metrics JSON
    if "json" in formats:
        metrics_path = output_dir / "metrics.json"
        with open(metrics_path, "w") as fh:
            json.dump(
                {"run_id": result.run_id, "metrics": result.metrics},
                fh,
                indent=2,
            )
        logger.info("Wrote metrics to %s", metrics_path)
        written.append(metrics_path)

    # Per-row results
    if result.result_df is not None:
        if "csv" in formats:
            csv_path = output_dir / "results.csv"
            result.result_df.to_csv(csv_path, index=False)
            logger.info("Wrote per-row results to %s", csv_path)
            written.append(csv_path)

        if "parquet" in formats:
            parquet_path = output_dir / "results.parquet"
            result.result_df.to_parquet(parquet_path, index=False)
            logger.info("Wrote per-row results to %s", parquet_path)
            written.append(parquet_path)

    return written
