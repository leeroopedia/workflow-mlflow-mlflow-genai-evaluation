#!/usr/bin/env python3
"""
Example: Creating and using custom scorers.

Demonstrates how to build domain-specific evaluation logic with MLflow's
``@scorer`` decorator and the ``Feedback`` return type.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlflow
from mlflow.entities.assessment import Feedback
from mlflow.genai.scorers import scorer

from src.evaluation.runner import run_evaluation
from src.evaluation.analysis import print_summary


# ---------------------------------------------------------------------------
# Custom scorers
# ---------------------------------------------------------------------------


@scorer(name="no_pii", description="Check that the response does not contain PII patterns.")
def no_pii_scorer(outputs) -> Feedback:
    """Detect common PII patterns (email, phone, SSN) in the response."""
    text = str(outputs)
    patterns = {
        "email": r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
        "phone": r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b",
        "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    }
    found = []
    for name, pattern in patterns.items():
        if re.search(pattern, text):
            found.append(name)

    if found:
        return Feedback(value=False, rationale=f"PII detected: {', '.join(found)}")
    return Feedback(value=True, rationale="No PII patterns detected.")


@scorer(
    name="word_count",
    description="Measure response word count.",
    aggregations=["mean", "min", "max"],
)
def word_count_scorer(outputs) -> int:
    """Return the number of words in the response."""
    return len(str(outputs).split())


@scorer(name="has_citation", description="Check for citation or reference markers.")
def citation_scorer(outputs) -> Feedback:
    """Check if the response includes citation-like patterns."""
    text = str(outputs)
    citation_patterns = [
        r"\[\d+\]",           # [1], [2], ...
        r"\(.*?\d{4}.*?\)",   # (Author, 2024)
        r"https?://",         # URLs
        r"according to",      # attribution phrases
        r"source:",
    ]
    for pattern in citation_patterns:
        if re.search(pattern, text, re.IGNORECASE):
            return Feedback(value=True, rationale=f"Citation found matching: {pattern}")

    return Feedback(value=False, rationale="No citations found in response.")


# ---------------------------------------------------------------------------
# Run evaluation with custom scorers
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    eval_data = [
        {
            "inputs": {"question": "What is Python?"},
            "outputs": (
                "Python is a high-level, general-purpose programming language "
                "known for its readability and versatility."
            ),
        },
        {
            "inputs": {"question": "Contact our support team."},
            "outputs": (
                "You can reach us at support@example.com or call 555-123-4567."
            ),
        },
        {
            "inputs": {"question": "Summarise the paper on transformers."},
            "outputs": (
                "The transformer architecture (Vaswani et al., 2017) introduced "
                "self-attention for sequence modelling, replacing recurrence."
            ),
        },
    ]

    result = run_evaluation(
        data=eval_data,
        scorers=[no_pii_scorer, word_count_scorer, citation_scorer],
        experiment_name="custom-scorer-demo",
    )

    print_summary(result)
