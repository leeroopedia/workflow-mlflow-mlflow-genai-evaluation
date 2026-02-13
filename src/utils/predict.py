"""
Predict-function factory.

Creates predict functions that wrap LLM API calls (OpenAI, etc.) so they can
be passed to ``mlflow.genai.evaluate(predict_fn=...)``.  The predict function
receives keyword arguments corresponding to the ``inputs`` dict keys in the
evaluation dataset and must return the model response.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable

logger = logging.getLogger(__name__)


def make_predict_fn(
    provider: str = "openai",
    model: str = "gpt-4o-mini",
    temperature: float = 0.0,
    max_tokens: int = 1024,
    system_prompt: str | None = None,
) -> Callable[..., str]:
    """Build a predict function backed by an LLM provider.

    The returned callable accepts arbitrary keyword arguments (the ``inputs``
    dict keys) and returns the model's text response as a string.

    Supported providers:

    * ``"openai"`` — requires the ``openai`` package and the
      ``OPENAI_API_KEY`` environment variable.
    * ``"echo"`` — a deterministic stub that echoes the inputs back.  Useful
      for testing the evaluation pipeline without making API calls.

    Args:
        provider: LLM provider name.
        model: Model identifier (e.g. ``"gpt-4o-mini"``).
        temperature: Sampling temperature.
        max_tokens: Maximum response tokens.
        system_prompt: Optional system message prepended to every request.

    Returns:
        A callable suitable for ``predict_fn``.
    """
    if provider == "echo":
        return _echo_predict_fn

    if provider == "openai":
        return _build_openai_predict_fn(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
        )

    raise ValueError(
        f"Unsupported provider '{provider}'. Supported: 'openai', 'echo'."
    )


# ---------------------------------------------------------------------------
# Provider implementations
# ---------------------------------------------------------------------------


def _echo_predict_fn(**kwargs: Any) -> str:
    """Deterministic predict function that echoes its inputs."""
    parts = [f"{k}: {v}" for k, v in sorted(kwargs.items())]
    return "Echo response — " + "; ".join(parts)


def _build_openai_predict_fn(
    model: str,
    temperature: float,
    max_tokens: int,
    system_prompt: str | None,
) -> Callable[..., str]:
    """Create a predict function backed by the OpenAI Chat Completions API."""

    def predict_fn(**kwargs: Any) -> str:
        import openai

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        # Build user message from all input fields
        user_content = "\n".join(f"{k}: {v}" for k, v in kwargs.items())
        messages.append({"role": "user", "content": user_content})

        client = openai.OpenAI()
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content

    return predict_fn
