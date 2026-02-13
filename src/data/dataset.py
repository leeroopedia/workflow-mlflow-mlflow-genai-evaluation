"""
Dataset preparation for GenAI evaluation.

Provides utilities to load, validate, and format evaluation datasets into the
structure expected by ``mlflow.genai.evaluate``.  Supported input sources are
CSV files, JSONL files, and in-memory Python objects (list[dict]).

The canonical dataset schema is a ``pandas.DataFrame`` with columns:

- **inputs** (dict, required) — the input payload sent to the predict function.
- **outputs** (str | dict, optional) — pre-computed model responses.
- **expectations** (dict, optional) — ground-truth values for scoring
  (e.g. ``expected_facts``, ``expected_response``).
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def load_dataset_from_csv(path: str | Path) -> pd.DataFrame:
    """Load an evaluation dataset from a CSV file.

    The CSV must contain at least an ``inputs`` column.  Values in ``inputs``,
    ``outputs``, and ``expectations`` columns are parsed as JSON when possible
    so that dict-valued fields round-trip correctly.

    Args:
        path: Filesystem path to the CSV file.

    Returns:
        A ``pandas.DataFrame`` ready for ``build_eval_dataset``.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)
    for col in ("inputs", "outputs", "expectations"):
        if col in df.columns:
            df[col] = df[col].apply(_try_parse_json)

    logger.info("Loaded %d rows from %s", len(df), path)
    return df


def load_dataset_from_jsonl(path: str | Path) -> pd.DataFrame:
    """Load an evaluation dataset from a JSON-Lines file.

    Each line must be a JSON object with at least an ``inputs`` key.

    Args:
        path: Filesystem path to the JSONL file.

    Returns:
        A ``pandas.DataFrame`` ready for ``build_eval_dataset``.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    records: list[dict[str, Any]] = []
    with open(path) as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {lineno} of {path}: {exc}"
                ) from exc

    df = pd.DataFrame(records)
    logger.info("Loaded %d rows from %s", len(df), path)
    return df


def build_eval_dataset(
    records: list[dict[str, Any]] | pd.DataFrame,
) -> pd.DataFrame:
    """Normalise *records* into the evaluation dataset schema.

    Accepts either a list of dictionaries or an existing DataFrame.  Validates
    that the required ``inputs`` column is present and coerces column types.

    Args:
        records: Raw evaluation data.

    Returns:
        A validated ``pandas.DataFrame`` with ``inputs`` (and optionally
        ``outputs``, ``expectations``) columns.

    Raises:
        ValueError: If ``inputs`` column is missing.
    """
    if isinstance(records, pd.DataFrame):
        df = records.copy()
    else:
        df = pd.DataFrame(records)

    if "inputs" not in df.columns:
        raise ValueError(
            "Evaluation dataset must contain an 'inputs' column. "
            f"Found columns: {list(df.columns)}"
        )

    # Ensure inputs values are dicts
    df["inputs"] = df["inputs"].apply(_ensure_dict)

    if "expectations" in df.columns:
        df["expectations"] = df["expectations"].apply(_ensure_dict)

    logger.info(
        "Built evaluation dataset: %d rows, columns=%s",
        len(df),
        list(df.columns),
    )
    return df


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _try_parse_json(value: Any) -> Any:
    """Attempt to parse a string as JSON; return the original on failure."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (json.JSONDecodeError, TypeError):
            pass
    return value


def _ensure_dict(value: Any) -> dict[str, Any]:
    """Coerce *value* to a dict, wrapping scalars if necessary."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        parsed = _try_parse_json(value)
        if isinstance(parsed, dict):
            return parsed
        # Wrap bare strings as {"text": value}
        return {"text": value}
    if pd.isna(value):
        return {}
    return {"value": value}
