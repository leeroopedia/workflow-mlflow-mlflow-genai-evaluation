"""Tests for configuration loading."""

from __future__ import annotations

import pytest

from src.utils.config import load_config


class TestLoadConfig:
    def test_defaults_returned_when_no_path(self):
        cfg = load_config(None)
        assert cfg["experiment_name"] == "genai-evaluation"
        assert "builtin" in cfg["scorers"]

    def test_yaml_override(self, tmp_path):
        cfg_file = tmp_path / "test.yaml"
        cfg_file.write_text("experiment_name: my-experiment\n")
        cfg = load_config(cfg_file)
        assert cfg["experiment_name"] == "my-experiment"
        # Defaults still present for non-overridden keys
        assert "dataset" in cfg

    def test_deep_merge(self, tmp_path):
        cfg_file = tmp_path / "test.yaml"
        cfg_file.write_text(
            "scorers:\n  builtin:\n    - name: safety\n"
        )
        cfg = load_config(cfg_file)
        assert cfg["scorers"]["builtin"] == [{"name": "safety"}]
        # Custom key from defaults should still be present
        assert "custom" in cfg["scorers"]

    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/config.yaml")
