"""Tests for predict function factory."""

from __future__ import annotations

import pytest

from src.utils.predict import make_predict_fn


class TestMakePredictFn:
    def test_echo_provider(self):
        fn = make_predict_fn(provider="echo")
        result = fn(question="What is Python?")
        assert "question" in result
        assert "Python" in result

    def test_unsupported_provider_raises(self):
        with pytest.raises(ValueError, match="Unsupported provider"):
            make_predict_fn(provider="unknown_provider")

    def test_echo_multiple_kwargs(self):
        fn = make_predict_fn(provider="echo")
        result = fn(question="test", context="some context")
        assert "question" in result
        assert "context" in result
