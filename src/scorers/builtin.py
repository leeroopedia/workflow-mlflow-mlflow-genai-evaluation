"""
Built-in scorer selection and configuration.

Wraps MLflow's built-in GenAI scorers (``Correctness``, ``Safety``,
``Guidelines``, etc.) and provides a registry for name-based lookup so that
scorers can be selected from a YAML configuration file.
"""

from __future__ import annotations

import logging
from typing import Any

from mlflow.genai.scorers import (
    Correctness,
    Guidelines,
    Safety,
)

# Attempt to import optional scorers that may not exist in all MLflow versions.
try:
    from mlflow.genai.scorers import Fluency
except ImportError:
    Fluency = None  # type: ignore[assignment,misc]

try:
    from mlflow.genai.scorers import RelevanceToQuery
except ImportError:
    RelevanceToQuery = None  # type: ignore[assignment,misc]

try:
    from mlflow.genai.scorers import RetrievalGroundedness
except ImportError:
    RetrievalGroundedness = None  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Registry mapping scorer names → constructor callables
# ---------------------------------------------------------------------------

BUILTIN_SCORER_REGISTRY: dict[str, type] = {
    "correctness": Correctness,
    "safety": Safety,
    "guidelines": Guidelines,
}

# Add optional scorers if available
if Fluency is not None:
    BUILTIN_SCORER_REGISTRY["fluency"] = Fluency
if RelevanceToQuery is not None:
    BUILTIN_SCORER_REGISTRY["relevance_to_query"] = RelevanceToQuery
if RetrievalGroundedness is not None:
    BUILTIN_SCORER_REGISTRY["retrieval_groundedness"] = RetrievalGroundedness


def get_builtin_scorers(
    scorer_configs: list[dict[str, Any]],
) -> list:
    """Instantiate built-in scorers from a list of configuration dicts.

    Each dict must contain a ``name`` key matching a registered scorer.
    Additional keys are forwarded as constructor kwargs (e.g.
    ``guidelines`` for the Guidelines scorer).

    Example config::

        scorer_configs:
          - name: correctness
          - name: safety
          - name: guidelines
            guidelines:
              - "Response must be in English."
              - "Response must be concise."

    Args:
        scorer_configs: List of scorer configuration dictionaries.

    Returns:
        List of instantiated scorer objects.

    Raises:
        ValueError: If a scorer name is not found in the registry.
    """
    scorers = []
    for cfg in scorer_configs:
        cfg = dict(cfg)  # shallow copy to avoid mutation
        name = cfg.pop("name")
        if name not in BUILTIN_SCORER_REGISTRY:
            available = ", ".join(sorted(BUILTIN_SCORER_REGISTRY))
            raise ValueError(
                f"Unknown built-in scorer '{name}'. Available: {available}"
            )

        cls = BUILTIN_SCORER_REGISTRY[name]
        scorer = cls(**cfg)
        logger.info("Configured built-in scorer: %s", name)
        scorers.append(scorer)

    return scorers
