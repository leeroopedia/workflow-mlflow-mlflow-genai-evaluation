# MLflow GenAI Evaluation Workflow

> Evaluate LLM applications, prompts, and AI agents using MLflow's GenAI evaluation framework with built-in and custom scorers.

## Overview

### What is this?

A structured workflow for measuring the quality of generative-AI applications. It packages MLflow's `mlflow.genai.evaluate` API into a ready-to-run project with configurable scorers, dataset loading, predict-function wrappers, and result analysis — so you can go from raw test data to aggregate quality metrics in a single command.

### Why use this?

Evaluating LLM outputs manually is slow, inconsistent, and hard to reproduce. This workflow automates the process: you provide a test dataset, choose quality dimensions (correctness, safety, custom rules), and the framework scores every response, logs the results to MLflow, and exports them for review. It replaces ad-hoc evaluation scripts with a repeatable, version-controlled pipeline.

### When to use this?

- Before deploying a new LLM-powered feature — validate quality baselines
- When comparing prompt variants or model versions side-by-side
- During CI/CD to gate deployments on quality thresholds
- After incident response to regression-test fixes against a curated test set

**Example use cases:**
- Score a RAG pipeline's answers for correctness and groundedness
- Check a customer-support chatbot for safety and policy compliance
- Evaluate prompt engineering changes with A/B metric comparisons
- Validate that an agent's tool-calling behaviour meets guidelines

---

## Quick Start

### Prerequisites

- Python 3.10+
- An MLflow tracking server (local is fine — one starts automatically)
- *(Optional)* An OpenAI API key if using the predict-function feature

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-mlflow-mlflow-genai-evaluation.git
cd workflow-mlflow-mlflow-genai-evaluation
pip install -r requirements.txt
```

### Basic Usage

Run the quick-start demo (no API key needed — uses pre-computed outputs):

```bash
python scripts/quick_eval.py
```

Run a full evaluation from a config file:

```bash
python scripts/evaluate.py --config config/default.yaml
```

---

## Project Structure

```
workflow-mlflow-mlflow-genai-evaluation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml              # Default evaluation configuration
│   └── with_predict_fn.yaml      # Config using an LLM predict function
├── data/
│   ├── eval_dataset.jsonl        # Sample dataset with inputs + outputs
│   └── eval_inputs_only.jsonl    # Sample dataset (inputs only, for predict_fn)
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py            # Dataset loading, validation, normalisation
│   ├── scorers/
│   │   ├── __init__.py
│   │   ├── builtin.py            # Built-in scorer registry and configuration
│   │   └── custom.py             # Custom scorer creation and examples
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── runner.py             # Evaluation orchestration
│   │   └── analysis.py           # Result summarisation and export
│   └── utils/
│       ├── __init__.py
│       ├── config.py             # YAML config loader with defaults
│       └── predict.py            # Predict-function factory (OpenAI, echo)
├── scripts/
│   ├── evaluate.py               # Main CLI entry point
│   └── quick_eval.py             # Minimal demo script
├── examples/
│   ├── custom_scorer_example.py  # PII detection, word count, citation check
│   └── trace_based_eval.py       # Evaluate from logged MLflow traces
└── tests/
    ├── __init__.py
    ├── test_dataset.py
    ├── test_config.py
    └── test_predict.py
```

**Why this structure?** The workflow is an evaluation/benchmarking pipeline, so the code is organised by responsibility: data loading (`src/data`), scorer definitions (`src/scorers`), evaluation orchestration (`src/evaluation`), and shared utilities (`src/utils`). Entry points live in `scripts/`, reusable examples in `examples/`, and sample data in `data/`. This mirrors common ML evaluation project layouts and scales naturally as you add more scorers or datasets.

---

## Configuration

All evaluation settings live in YAML files under `config/`. Copy and customise:

```bash
cp config/default.yaml config/my_eval.yaml
python scripts/evaluate.py --config config/my_eval.yaml
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `experiment_name` | MLflow experiment to log results under | `"genai-evaluation"` |
| `dataset.format` | Input file format (`jsonl` or `csv`) | `"jsonl"` |
| `dataset.path` | Path to the evaluation dataset | `"data/eval_dataset.jsonl"` |
| `scorers.builtin` | List of built-in scorer configs (name + kwargs) | Correctness, Safety |
| `scorers.custom` | Names of custom scorers to include | `[]` |
| `predict_fn.provider` | LLM provider (`openai`, `echo`) | `null` (disabled) |
| `predict_fn.model` | Model name for the predict function | `"gpt-4o-mini"` |
| `output.dir` | Directory for exported results | `"outputs"` |
| `output.formats` | Export formats (`csv`, `json`, `parquet`) | `["csv", "json"]` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows five steps:

#### 1. Prepare Evaluation Dataset

Create a JSONL file where each line is a JSON object:

```json
{
  "inputs": {"question": "What is MLflow?"},
  "outputs": "MLflow is an open-source ML platform.",
  "expectations": {"expected_facts": ["MLflow is open-source", "ML platform"]}
}
```

- **`inputs`** (required): dict of input fields passed to the predict function or used by scorers.
- **`outputs`** (optional): pre-computed model responses. Required if no `predict_fn` is configured.
- **`expectations`** (optional): ground-truth data for scorers like Correctness.

#### 2. Define or Select Scorers

Configure scorers in your YAML config:

```yaml
scorers:
  builtin:
    - name: correctness
    - name: safety
    - name: guidelines
      guidelines:
        - "Response must be factually accurate."
        - "Response should be under 200 words."
  custom:
    - response_length
    - contains_keywords
```

Available built-in scorers:

| Scorer | What it measures | Requires |
|--------|-----------------|----------|
| `correctness` | Expected facts supported by the response | `expectations` |
| `safety` | Response is free of harmful content | `outputs` |
| `guidelines` | Adherence to custom rubric rules | `outputs` + `guidelines` param |

#### 3. Define Predict Function (Optional)

If your dataset has only `inputs` (no `outputs`), configure a predict function:

```yaml
predict_fn:
  provider: "openai"
  model: "gpt-4o-mini"
  temperature: 0.0
  system_prompt: "You are a helpful assistant."
```

Requires `OPENAI_API_KEY` set in your environment.

#### 4. Run Evaluation

```bash
python scripts/evaluate.py --config config/default.yaml
```

Or with CLI overrides:

```bash
python scripts/evaluate.py \
  --dataset data/eval_dataset.jsonl \
  --experiment-name my-experiment \
  --output-dir outputs/run1 \
  --no-predict
```

#### 5. Analyse Results

Results are printed to stdout and exported to the configured output directory:

- `outputs/metrics.json` — aggregate metrics
- `outputs/results.csv` — per-row scores with rationales

View results in the MLflow UI:

```bash
mlflow ui
# Open http://localhost:5000
```

### Advanced Options

| CLI Flag | Description |
|----------|-------------|
| `--config` | Path to YAML configuration file |
| `--dataset` | Override dataset path |
| `--experiment-name` | Override MLflow experiment name |
| `--output-dir` | Override output directory |
| `--provider` | LLM provider for predict function |
| `--model` | LLM model name |
| `--no-predict` | Skip predict function (dataset must have outputs) |

### Writing Custom Scorers

```python
from mlflow.entities.assessment import Feedback
from mlflow.genai.scorers import scorer

@scorer(name="my_check", description="My custom quality check.")
def my_check(outputs, expectations=None) -> Feedback:
    passed = "error" not in str(outputs).lower()
    return Feedback(
        value=passed,
        rationale="No error keywords found." if passed else "Error keyword detected.",
    )
```

See `examples/custom_scorer_example.py` for more patterns (PII detection, word count, citation checking).

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

This project follows standard Python conventions. Format with:

```bash
ruff format .
ruff check . --fix
```

---

## References

- [MLflow GenAI Evaluation Documentation](https://mlflow.org/docs/latest/genai/eval-monitor/)
- [MLflow Scorers Reference](https://mlflow.org/docs/latest/genai/eval-monitor/)
- [MLflow GitHub Repository](https://github.com/mlflow/mlflow)
- [MLflow `mlflow.genai.evaluate` API](https://mlflow.org/docs/latest/python_api/mlflow.genai.html)

---

## License

This project is provided under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0), consistent with the MLflow project.
