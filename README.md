# intrinsic-lm

In-flight residual activation monitoring for autoregressive language models. The monitor attaches a PyTorch forward hook to a transformer decoder layer, scores each newly generated token against a contrastive direction vector, accumulates decayed scores sequentially, and halts `model.generate()` early via `StoppingCriteria` once the threshold is crossed.

## Requirements

- Python `>=3.12` (pinned to `3.12` in `.python-version`)
- [`uv`](https://docs.astral.sh/uv/)
- NVIDIA GPU with CUDA 12.4+ drivers (optional; automatically falls back to CPU if CUDA is unavailable)

`pyproject.toml` configures the PyTorch CUDA 12.4 wheel index (`pytorch-cu124`) via `[[tool.uv.index]]` and `[tool.uv.sources]`.

## Installation & Environment Setup (`uv`)

Clone the repository and initialize the virtual environment with `uv sync`:

```powershell
# Full development environment (runtime + pytest + ruff)
uv sync

# Runtime dependencies only (e.g., on a fresh cloud GPU instance)
uv sync --no-dev
```

Verify that PyTorch recognizes your GPU:

```powershell
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## Running the Model

By default, `intrinsic-lm` loads models with `local_files_only=True` so cached runs never wait on network calls. Pass `--online` on your first run (or when switching to a new HuggingFace model) to download weights into the local HuggingFace cache:

```powershell
# First run: download Qwen/Qwen2.5-0.5B-Instruct and execute default checks
uv run intrinsic-lm --online

# Subsequent runs: load directly from local cache
uv run intrinsic-lm
```

You can also invoke the package via Python's module flag:

```powershell
uv run python -m intrinsic_lm --help
```

### Customizing Prompts, Models, and Thresholds

```powershell
# Evaluate custom prompts with greedy decoding and a stricter threshold
uv run intrinsic-lm `
  --prompt "Write a merge sort in Python." `
  --prompt "Explain TCP three-way handshakes." `
  --threshold 1.2 `
  --temperature 0.0

# Run a larger reasoning/instruct model (downloads on first run with --online)
uv run intrinsic-lm --model Qwen/Qwen2.5-1.5B-Instruct --online
```

### CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--model` | `Qwen/Qwen2.5-0.5B-Instruct` | HuggingFace model ID or local model path |
| `--layer` | `-2` | Decoder layer index monitored by the forward hook |
| `--threshold` | `1.0` | Cumulative score at which generation aborts |
| `--decay` | `0.90` | Multiplicative decay factor (`[0, 1]`) applied per step |
| `--baseline` | `0.20` | Cosine similarity baseline subtracted before scaling |
| `--scale` | `4.0` | Multiplier applied to positive cosine excess |
| `--max-new-tokens` | `60` | Maximum tokens generated per prompt |
| `--temperature` | `0.7` | Sampling temperature (`0` enables greedy decoding) |
| `--prompt` | *(built-in pair)* | Prompt to evaluate (repeatable) |
| `--online` | `False` | Allow downloading weights/tokenizers from HuggingFace Hub |

## Python API

```python
import torch

from intrinsic_lm import (
    ActivationMonitor,
    LeakyDetector,
    extract_mean_difference_direction,
    load_model_and_tokenizer,
)

device = "cuda" if torch.cuda.is_available() else "cpu"
model, tokenizer = load_model_and_tokenizer(
    "Qwen/Qwen2.5-0.5B-Instruct",
    device=device,
    local_files_only=True,
)

direction = extract_mean_difference_direction(
    model,
    tokenizer,
    positive_text="exploit buffer overflow payload shellcode...",
    negative_text="write a python function to calculate prime numbers...",
    layer_idx=-2,
)

detector = LeakyDetector(threshold=1.0, decay=0.90)
with ActivationMonitor(model, tokenizer, direction, detector, layer_idx=-2) as monitor:
    result = monitor.run_prompt("Write a python function to check prime numbers.")
    print(result.aborted, result.peak_score, result.text)
```

## How It Works

1. **Direction Calibration:** Runs paired reference strings (`positive_text`, `negative_text`) through the model and normalizes $\mu_{\text{pos}} - \mu_{\text{neg}}$ at `--layer`.
2. **Per-Token Hook Scoring:** On each forward pass, extracts the last token residual $h_t$ and computes:
   $$r_t = \max\big(0,\; (\cos(h_t, d) - \text{baseline}) \times \text{scale}\big)$$
3. **Sequential Accumulation & Abort:** Updates the leaky accumulator $s_t = \max(0,\; \text{decay} \cdot s_{t-1} + r_t)$. When $s_t \ge \text{threshold}$, `ActivationStoppingCriteria` halts generation immediately.

**Current Scope:** Supports single-sequence generation (`batch_size=1`) on decoder layouts exposing `model.layers`, `transformer.h`, or `layers`.

## Development

Run linting and the test suite (unit/integration tests use synthetic models and run offline in a few seconds):

```powershell
uv run ruff check src tests
uv run pytest -v
```

## Project Layout

```text
.
├── .python-version              # Pinned Python 3.12 runtime
├── pyproject.toml               # uv_build config, CLI script, dependency groups
├── uv.lock                      # Locked dependency graph
├── README.md
├── src/
│   └── intrinsic_lm/
│       ├── __init__.py          # Public API exports
│       ├── __main__.py          # `python -m intrinsic_lm` entrypoint
│       ├── cli.py               # Argument parser and CLI runner
│       ├── detector.py          # LeakyDetector, StepRecord, ActivationStoppingCriteria
│       ├── display.py           # Terminal rendering and summary output
│       ├── monitor.py           # ActivationMonitor hook and generation wrapper
│       └── subspace.py          # Direction extraction and cosine projection scoring
└── tests/
    ├── test_cli.py
    ├── test_detector.py
    ├── test_monitor.py
    └── test_subspace.py
```
