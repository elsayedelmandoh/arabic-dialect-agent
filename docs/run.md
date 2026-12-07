# Running the benchmark

## On a free Colab T4

1. Open [notebooks/egyptian_dialect_eval_t4.ipynb](../notebooks/egyptian_dialect_eval_t4.ipynb) in Colab, or paste the GitHub URL into Colab's open dialog.
2. `Runtime > Change runtime type > T4 GPU`, then `Runtime > Run all`.
3. Accept the "notebook was not authored by Google" warning. It appears because the notebook is loaded from GitHub.

The notebook does three things: clone the branch, install `requirements.txt`, and run

```bash
python -m eval.run --models karnak,nile,fattah --max-new-tokens 200 --samples 3 --summary-json --out results/t4.json
```

Colab already has torch, so the install is Transformers, accelerate, bitsandbytes and sentencepiece. The first run downloads about 25 GB of weights into the Colab disk; a fresh T4 session takes roughly ten minutes of download and install before the first answer, then a few minutes per model.

## On any GPU machine

```bash
pip install -r requirements.txt      # or: uv sync
python -m eval.run --out results/t4.json
```

An 8 GB card is enough: models load one at a time in 4-bit NF4, so the peak is the largest model (about 3.5 GB of weights) plus the KV cache. `--no-4bit` loads float16 weights and needs about 14 GB for Karnak-6B.

## What a run produces

`--out` writes one JSON file with everything the run knows:

```json
{
  "run": {"date": "...", "cases": 20, "checks": 47, "decoding": "greedy",
          "max_new_tokens": 200, "load_in_4bit": true, "device": "cuda",
          "gpu": "Tesla T4", "torch": "...", "transformers": "...", "python": "..."},
  "models": {
    "karnak": {"label": "Karnak-6B", "overall": 0.0, "categories": {"dialect": 0.0},
               "seconds": 0.0, "new_tokens": 0,
               "cases": [{"id": "d1-proverb", "passed": 0, "total": 2, "checks": [true, false], "answer": "..."}]}
  }
}
```

Every answer is kept with its per-check detail, so a score that looks wrong can be traced to the exact text and the exact check that failed.

## Useful flags

| Flag | What it does |
| --- | --- |
| `--models karnak,nile,fattah` | which models to run, in that order |
| `--limit 5` | first N cases only, for a quick pass |
| `--max-new-tokens 200` | generation cap, the same for every model |
| `--no-4bit` | float16 instead of NF4 |
| `--samples 3` | print the full answer for the first N cases |
| `--summary-json` | print the scores as one JSON line |
| `--stub` | run the whole pipeline without loading a model |

## Adding a model

Add an entry to `MODELS` in `eval/models.py` with the Hugging Face id, label, parameter count, license and origin, then pass its key to `--models`. Anything with a chat template and `AutoModelForCausalLM` support works; nothing else in the harness is model-specific.
