"""
Custom scorer creation utilities.

Provides helpers for defining evaluation scorers using the ``@scorer``
decorator from ``mlflow.genai.scorers``.  Custom scorers allow arbitrary
Python logic — regex checks, length constraints, JSON-schema validation,
latency budgets, etc.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

from mlflow.entities.assessment import Feedback
from mlflow.genai.scorers import scorer

logger = logging.getLogger(__name__)


def create_custom_scorer(
    name: str,
    fn: Callable[..., int | float | bool | str | Feedback | list[Feedback]],
    description: str | None = None,
    aggregations: list[str] | None = None,
):
    """Wrap *fn* as an MLflow ``Scorer`` using the ``@scorer`` decorator.

    This is a convenience wrapper for programmatic (non-decorator) scorer
    creation.  The resulting object can be passed directly to
    ``mlflow.genai.evaluate(scorers=[...])``.

    Args:
        name: Display name for the scorer.
        fn: A callable with any subset of the keyword arguments
            ``inputs``, ``outputs``, ``expectations``, ``trace``.
        description: Human-readable description of what this scorer measures.
        aggregations: Optional list of aggregation methods (e.g.
            ``["mean", "max"]``).

    Returns:
        An ``mlflow.genai.scorers.Scorer`` instance.
    """
    decorated = scorer(fn, name=name, description=description, aggregations=aggregations)
    logger.info("Created custom scorer: %s", name)
    return decorated


# ---------------------------------------------------------------------------
# Example custom scorers — ready to use or adapt
# ---------------------------------------------------------------------------


@scorer(name="response_length", description="Check that the response exceeds a minimum character count.")
def response_length_scorer(outputs: Any, expectations: dict[str, Any] | None = None) -> Feedback:
    """Score based on response length.

    If ``expectations`` contains a ``min_length`` key, the response must be at
    least that many characters.  Otherwise a default threshold of 1 is used.
    """
    min_len: int = 1
    if expectations and "min_length" in expectations:
        min_len = int(expectations["min_length"])

    text = str(outputs) if outputs is not None else ""
    passed = len(text) >= min_len
    return Feedback(
        value=passed,
        rationale=f"Response length {len(text)} {'>='}  minimum {min_len}."
        if passed
        else f"Response length {len(text)} < minimum {min_len}.",
    )


@scorer(name="contains_keywords", description="Verify the response contains all required keywords.")
def contains_keywords_scorer(
    outputs: Any, expectations: dict[str, Any] | None = None
) -> Feedback:
    """Score based on keyword presence.

    Expects ``expectations["keywords"]`` to be a list of strings.  Each keyword
    is checked case-insensitively.
    """
    if not expectations or "keywords" not in expectations:
        return Feedback(value=True, rationale="No keywords to check.")

    keywords: list[str] = expectations["keywords"]
    text = str(outputs).lower() if outputs is not None else ""
    missing = [kw for kw in keywords if kw.lower() not in text]

    if missing:
        return Feedback(
            value=False,
            rationale=f"Missing keywords: {missing}",
        )
    return Feedback(
        value=True,
        rationale="All required keywords present.",
    )


@scorer(name="json_valid", description="Verify the response is valid JSON.")
def json_valid_scorer(outputs: Any) -> bool:
    """Return ``True`` when the model output is valid JSON."""
    import json as _json

    try:
        _json.loads(str(outputs))
        return True
    except (ValueError, TypeError):
        return False
