"""
Configuration loader for the evaluation workflow.

Reads a YAML configuration file and returns a plain dictionary.  The config
schema covers dataset paths, scorer selection, predict-function parameters,
and MLflow settings.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default configuration values
# ---------------------------------------------------------------------------

DEFAULTS: dict[str, Any] = {
    "experiment_name": "genai-evaluation",
    "dataset": {
        "format": "jsonl",
        "path": "data/eval_dataset.jsonl",
    },
    "scorers": {
        "builtin": [
            {"name": "correctness"},
            {"name": "safety"},
        ],
        "custom": [],
    },
    "predict_fn": None,
    "output": {
        "dir": "outputs",
        "formats": ["csv", "json"],
    },
}


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load and merge a YAML configuration file with defaults.

    Args:
        path: Path to a YAML file.  When *None*, returns the built-in
            defaults.

    Returns:
        Merged configuration dictionary.
    """
    config = _deep_copy_dict(DEFAULTS)

    if path is not None:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path) as fh:
            user_cfg = yaml.safe_load(fh) or {}

        config = _deep_merge(config, user_cfg)
        logger.info("Loaded config from %s", path)
    else:
        logger.info("Using default configuration")

    return config


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into *base*."""
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _deep_copy_dict(d: dict) -> dict:
    """Return a deep copy of a nested dict (lists are shallow-copied)."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out[k] = _deep_copy_dict(v)
        elif isinstance(v, list):
            out[k] = list(v)
        else:
            out[k] = v
    return out
