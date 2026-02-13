#!/usr/bin/env python3
"""
Example: Trace-based evaluation.

Shows how to evaluate an application that already produces MLflow traces,
without needing to re-run the predict function during evaluation.  This is
useful when you have logged traces from production or staging and want to
score them after the fact.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlflow
from mlflow.genai.scorers import Correctness, Safety

from src.evaluation.runner import run_evaluation
from src.evaluation.analysis import print_summary


def traced_application(question: str) -> str:
    """A simple application decorated with MLflow tracing."""
    # In a real application this would call an LLM, RAG pipeline, etc.
    responses = {
        "What is MLflow?": "MLflow is an open-source ML lifecycle platform.",
        "What is Python?": "Python is a programming language.",
    }
    return responses.get(question, "I don't know.")


# Apply MLflow tracing decorator
traced_application = mlflow.trace(traced_application)


if __name__ == "__main__":
    mlflow.set_experiment("trace-based-eval-demo")

    # Step 1: Generate traces by running the application
    questions = ["What is MLflow?", "What is Python?"]
    traces = []
    for q in questions:
        traced_application(question=q)

    # Step 2: Retrieve the traces from MLflow
    logged_traces = mlflow.search_traces(
        return_type="list",
        max_results=len(questions),
    )

    # Step 3: Evaluate using the collected traces
    result = run_evaluation(
        data=logged_traces,
        scorers=[Correctness(), Safety()],
        experiment_name="trace-based-eval-demo",
    )

    print_summary(result)
