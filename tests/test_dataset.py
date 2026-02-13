"""Tests for dataset preparation utilities."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.data.dataset import (
    build_eval_dataset,
    load_dataset_from_csv,
    load_dataset_from_jsonl,
)


class TestBuildEvalDataset:
    def test_from_list_of_dicts(self):
        records = [
            {"inputs": {"question": "Q1"}, "outputs": "A1"},
            {"inputs": {"question": "Q2"}, "outputs": "A2"},
        ]
        df = build_eval_dataset(records)
        assert len(df) == 2
        assert "inputs" in df.columns
        assert df.iloc[0]["inputs"] == {"question": "Q1"}

    def test_from_dataframe(self):
        df_in = pd.DataFrame(
            [{"inputs": {"q": "hello"}, "outputs": "world"}]
        )
        df_out = build_eval_dataset(df_in)
        assert len(df_out) == 1

    def test_missing_inputs_column_raises(self):
        with pytest.raises(ValueError, match="inputs"):
            build_eval_dataset([{"outputs": "A1"}])

    def test_string_inputs_coerced_to_dict(self):
        records = [{"inputs": "plain text"}]
        df = build_eval_dataset(records)
        assert isinstance(df.iloc[0]["inputs"], dict)

    def test_expectations_coerced_to_dict(self):
        records = [
            {
                "inputs": {"q": "test"},
                "expectations": '{"expected_facts": ["fact1"]}',
            }
        ]
        df = build_eval_dataset(records)
        assert isinstance(df.iloc[0]["expectations"], dict)


class TestLoadFromJsonl:
    def test_load_valid_jsonl(self, tmp_path):
        file = tmp_path / "data.jsonl"
        rows = [
            {"inputs": {"q": "Q1"}, "outputs": "A1"},
            {"inputs": {"q": "Q2"}, "outputs": "A2"},
        ]
        file.write_text("\n".join(json.dumps(r) for r in rows))

        df = load_dataset_from_jsonl(file)
        assert len(df) == 2

    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_dataset_from_jsonl("/nonexistent/path.jsonl")

    def test_invalid_json_raises(self, tmp_path):
        file = tmp_path / "bad.jsonl"
        file.write_text("not json\n")
        with pytest.raises(ValueError, match="Invalid JSON"):
            load_dataset_from_jsonl(file)


class TestLoadFromCsv:
    def test_load_valid_csv(self, tmp_path):
        file = tmp_path / "data.csv"
        file.write_text(
            'inputs,outputs\n'
            '"{""question"": ""Q1""}","A1"\n'
            '"{""question"": ""Q2""}","A2"\n'
        )
        df = load_dataset_from_csv(file)
        assert len(df) == 2

    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_dataset_from_csv("/nonexistent/path.csv")
