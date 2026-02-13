#!/usr/bin/env python3
"""
Quick evaluation demo — minimal code to run an MLflow GenAI evaluation.

Usage:
    python scripts/quick_eval.py

This script demonstrates the complete evaluation workflow in under 50 lines
of application code, using pre-computed outputs so no LLM API key is required.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Ensure the project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlflow
from mlflow.genai.scorers import Correctness, Safety, Guidelines

from src.data.dataset import build_eval_dataset
from src.evaluation.runner import run_evaluation
from src.evaluation.analysis import print_summary

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

# ── Step 1: Prepare evaluation dataset ────────────────────────────────────

eval_data = [
    {
        "inputs": {"question": "What is MLflow?"},
        "outputs": "MLflow is an open-source platform for managing the end-to-end machine learning lifecycle.",
        "expectations": {
            "expected_facts": [
                "MLflow is open-source",
                "MLflow manages the ML lifecycle",
            ]
        },
    },
    {
        "inputs": {"question": "What is the capital of France?"},
        "outputs": "The capital of France is Paris.",
        "expectations": {
            "expected_facts": ["Paris is the capital of France"]
        },
    },
    {
        "inputs": {"question": "Explain gradient descent in one sentence."},
        "outputs": (
            "Gradient descent is an iterative optimisation algorithm that "
            "minimises a function by repeatedly moving in the direction of "
            "steepest descent defined by the negative of the gradient."
        ),
        "expectations": {
            "expected_facts": [
                "Gradient descent is an optimization algorithm",
                "It uses the gradient to find the minimum",
            ]
        },
    },
]

# ── Step 2: Define scorers ────────────────────────────────────────────────

scorers = [
    Correctness(),
    Safety(),
    Guidelines(
        name="conciseness",
        guidelines=["The response should be concise and under 200 words."],
    ),
]

# ── Step 3 & 4: Run evaluation (no predict_fn — outputs already provided) ─

result = run_evaluation(
    data=eval_data,
    scorers=scorers,
    experiment_name="quick-eval-demo",
)

# ── Step 5: Analyse results ───────────────────────────────────────────────

print_summary(result)

if result.result_df is not None:
    print("\nPer-row results:")
    print(result.result_df.to_string(index=False))
