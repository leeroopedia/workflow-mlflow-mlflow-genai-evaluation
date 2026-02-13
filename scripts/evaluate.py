#!/usr/bin/env python3
"""
Run an MLflow GenAI evaluation.

Usage:
    python scripts/evaluate.py --config config/default.yaml
    python scripts/evaluate.py --dataset data/eval_dataset.jsonl
    python scripts/evaluate.py --help

The script loads an evaluation dataset, configures scorers, optionally builds
a predict function, and runs ``mlflow.genai.evaluate``.  Results are printed
to stdout and optionally exported to disk.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Ensure the project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config
from src.data.dataset import (
    build_eval_dataset,
    load_dataset_from_csv,
    load_dataset_from_jsonl,
)
from src.scorers.builtin import get_builtin_scorers
from src.scorers.custom import (
    response_length_scorer,
    contains_keywords_scorer,
)
from src.evaluation.runner import run_evaluation
from src.evaluation.analysis import print_summary, export_results
from src.utils.predict import make_predict_fn

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a YAML configuration file (see config/default.yaml).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Path to a dataset file (CSV or JSONL). Overrides config.",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="MLflow experiment name. Overrides config.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for result exports. Overrides config.",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        help="LLM provider for the predict function (openai, echo).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="LLM model name for the predict function.",
    )
    parser.add_argument(
        "--no-predict",
        action="store_true",
        help="Skip predict function (dataset must have 'outputs' column).",
    )

    args = parser.parse_args()

    # ── Load config ───────────────────────────────────────────────────────
    config = load_config(args.config)

    # ── Load dataset ──────────────────────────────────────────────────────
    dataset_path = args.dataset or config["dataset"]["path"]
    dataset_fmt = config["dataset"].get("format", "jsonl")
    if args.dataset:
        dataset_fmt = "csv" if args.dataset.endswith(".csv") else "jsonl"

    logger.info("Loading dataset from %s (format=%s)", dataset_path, dataset_fmt)
    if dataset_fmt == "csv":
        df = load_dataset_from_csv(dataset_path)
    else:
        df = load_dataset_from_jsonl(dataset_path)
    df = build_eval_dataset(df)

    # ── Build scorers ─────────────────────────────────────────────────────
    scorers: list = []
    builtin_cfgs = config.get("scorers", {}).get("builtin", [])
    if builtin_cfgs:
        scorers.extend(get_builtin_scorers(builtin_cfgs))

    # Add configured custom scorers
    custom_names = config.get("scorers", {}).get("custom", [])
    available_custom = {
        "response_length": response_length_scorer,
        "contains_keywords": contains_keywords_scorer,
    }
    for name in custom_names:
        if name in available_custom:
            scorers.append(available_custom[name])
        else:
            logger.warning("Unknown custom scorer '%s' — skipping", name)

    if not scorers:
        logger.error("No scorers configured. Add scorers to your config file.")
        sys.exit(1)

    # ── Build predict function (optional) ─────────────────────────────────
    predict_fn = None
    if not args.no_predict and config.get("predict_fn") is not None:
        predict_cfg = config["predict_fn"]
        provider = args.provider or predict_cfg.get("provider", "openai")
        model = args.model or predict_cfg.get("model", "gpt-4o-mini")
        predict_fn = make_predict_fn(
            provider=provider,
            model=model,
            temperature=predict_cfg.get("temperature", 0.0),
            max_tokens=predict_cfg.get("max_tokens", 1024),
            system_prompt=predict_cfg.get("system_prompt"),
        )
    elif args.provider:
        predict_fn = make_predict_fn(
            provider=args.provider,
            model=args.model or "gpt-4o-mini",
        )

    # ── Run evaluation ────────────────────────────────────────────────────
    experiment_name = args.experiment_name or config.get("experiment_name")
    result = run_evaluation(
        data=df,
        scorers=scorers,
        predict_fn=predict_fn,
        experiment_name=experiment_name,
    )

    # ── Display and export results ────────────────────────────────────────
    print_summary(result)

    output_dir = args.output_dir or config.get("output", {}).get("dir")
    output_fmts = config.get("output", {}).get("formats", ["csv", "json"])
    if output_dir:
        written = export_results(result, output_dir, formats=output_fmts)
        for p in written:
            logger.info("Exported: %s", p)

    logger.info("Done.")


if __name__ == "__main__":
    main()
