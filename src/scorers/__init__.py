"""Scorer definitions — built-in selection and custom scorer creation."""

from src.scorers.builtin import get_builtin_scorers, BUILTIN_SCORER_REGISTRY
from src.scorers.custom import create_custom_scorer

__all__ = [
    "get_builtin_scorers",
    "BUILTIN_SCORER_REGISTRY",
    "create_custom_scorer",
]
