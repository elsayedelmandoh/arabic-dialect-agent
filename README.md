# Egyptian Dialect Eval

Twenty Egyptian Arabic prompts in Arabic script and Arabizi, scored the same way across Karnak-6B, Nile-Chat-4B and Fattah-2.5B, on one free Colab T4.


## Table of Contents
* [Overview](#overview)
  - [Why these three models](#why-these-three-models)
  - [Results](#results)
  - [Generation on the T4](#generation-on-the-t4)
* [Key Features](#key-features)
* [Setup](#setup)
  - [0. Prerequisites](#0-prerequisites)
  - [1. Clone the Repository](#1-clone-the-repository)
  - [2. Create the Environment](#2-create-the-environment)
  - [3. Environment Variables](#3-environment-variables)
  - [4. Usage](#4-usage)
* [Project Structure](#project-structure)
* [Contributing](#contributing)
* [Author](#author)
* [License](#license)
* [Status](#status)


## Overview
* **Problem:** an Arabic model that answers in fluent MSA can still miss what an Egyptian actually said. Proverb, slang, an Arabizi message written in Latin letters, a five-word WhatsApp apology, a restaurant that may not exist: these are the everyday cases that decide whether a model is usable in Egypt, and they are invisible in MSA benchmarks.
* **Goal:** a small benchmark you can run yourself, for free, on the hardware Colab gives you, that separates models on Egyptian dialect instead of standard Arabic.
* **Solution:** twenty prompts across six categories, every answer scored by a deterministic rubric (no judge model, no seed), run greedily with the same settings for every model. Scores, per-category scores and the full answer text are written to one JSON file.
* **Results:** on the T4 run recorded below, Karnak-6B leads overall with TBD, ahead of Nile-Chat-4B at TBD and Fattah-2.5B at TBD. The gap is widest on TBD.

### Why these three models

| Model | Hugging Face | Parameters | License | Where it comes from |
| --- | --- | --- | --- | --- |
| Karnak-6B | `Applied-Innovation-Center/Karnak-6B-v1.0` | 5.94B | Apache 2.0 | MCIT Applied Innovation Center, Egypt: Qwen3-4B-Instruct-2507 depth-extended and retrained for Arabic |
| Nile-Chat-4B | `MBZUAI-Paris/Nile-Chat-4B` | 3.88B | Gemma | MBZUAI France Lab: Gemma-3-4B instruction-tuned on Egyptian dialect, both scripts |
| Fattah-2.5B | `belal212/Fattah-2.5B-preview` | 2.64B | Apache 2.0 | Independent release: Qwen3-1.7B-Base depth-up scaled and trained on Egyptian data |

Karnak is the model under test: an Egyptian national model released by a government centre, which is why it is the one this repo is built around. Nile-Chat and Fattah are the comparison points, one trained for exactly this job and one small and cheap. Details and prompt formats: [docs/models.md](docs/models.md).

### Results

TBD_TABLE

TBD_RESULTS_NOTE

### Generation on the T4

TBD_TIMING

TBD_TIMING_NOTE


## Key Features
* **Twenty real Egyptian prompts:** proverbs, slang, Arabizi in Latin script, format and length constraints given in dialect, local knowledge, register shifts and one case where the right answer is "I don't know" (`data/cases.jsonl`).
* **Deterministic scoring:** every check is a string test over folded Arabic, so the same answers always produce the same score (`eval/score.py`). No judge model, no API key, nothing to pay for.
* **Auditable:** the full text of every answer is saved next to its score in the run output, so a check that looks wrong can be read and fixed.
* **Same settings for every model:** greedy decoding, one turn, no tools, `max_new_tokens` fixed at 200.
* **Runs on a free T4:** 4-bit loading, one model at a time, about 25 GB of downloads for all three.
* **Tests without a GPU:** 17 pytest tests cover folding, every check type, the case file and the scoring pipeline; `--stub` runs the whole pipeline with no model loaded.


## Setup

0. Prerequisites
Before running this project, ensure you have the following installed:
* [Git](https://git-scm.com/)
* [uv](https://docs.astral.sh/uv/)
* Python 3.10 or newer
* A GPU with 8 GB or more, or a free Colab T4. About 30 GB of disk for the three models.

1. Clone the Repository
```bash
git clone https://github.com/elsayedelmandoh/egyptian-dialect-eval
cd egyptian-dialect-eval
```

2. Create the Environment
```bash
uv sync
```
Without uv: `pip install -r requirements.txt`.

3. Environment Variables
No API keys. The two optional variables only control where the weights are cached and how the tokenizer uses threads:
```bash
cp .env.example .env
```

4. Usage

The shortest path is the Colab notebook: open [notebooks/egyptian_dialect_eval_t4.ipynb](notebooks/egyptian_dialect_eval_t4.ipynb) in Colab, pick `Runtime > Change runtime type > T4 GPU`, then `Run all`.

From a terminal on any GPU machine:
```bash
python -m eval.run --models karnak,nile,fattah --out results/t4.json
```
```bash
# one model, first five cases, answers printed for the first two
python -m eval.run --models karnak --limit 5 --samples 2
```
```bash
# check the scoring pipeline without loading a model
python -m eval.run --stub --models karnak
```
```bash
# tests
uv run pytest
```

Flags: `--models` picks any of `karnak,nile,fattah`; `--limit` shortens the case list; `--max-new-tokens` (default 200); `--no-4bit` loads in float16; `--out` writes the full results JSON; `--summary-json` prints the scores as one JSON line; `--samples N` prints the full answer for the first N cases.

A full three-model run on a T4 takes TBD_MINUTES minutes, most of it downloading and loading weights.


## Project Structure
```
data/cases.jsonl   the twenty cases and their rubric checks
eval/score.py      folding and the check types
eval/cases.py      case loading and validation
eval/models.py     the three model ids, the loader and the greedy answer call
eval/run.py        the CLI: run, score, print the tables, write the JSON
notebooks/         the Colab notebook that runs everything on a T4
tests/             pytest tests for folding, checks, cases and the pipeline
docs/              benchmark design, model notes, and how to run a run
results/           results of the recorded run
```

How the rubric works, case by case, and what it does not measure: [docs/benchmark.md](docs/benchmark.md).


## Contributing
Contributions are welcome! If you'd like to improve this project, please follow these steps:
1. Fork the repository.
2. Create a branch for your feature or bug fix (git checkout -b feature/my-new-feature).
3. Commit your changes with clear messages (git commit -m 'add some feature').
4. Push to your fork (git push origin feature/my-new-feature)
5. Open a pull request.

A new case needs a prompt, a category, a script and checks that a correct answer would pass: add it to `data/cases.jsonl` and run `uv run pytest`.


## Author

developed by

* elsayed elmandoh - nlp/llm engineer - [elsayedelmandoh.github.io](https://elsayedelmandoh.github.io/)


## License

No license file is included yet, so the harness code is not licensed for reuse. The three models keep their own licenses: Karnak-6B and Fattah-2.5B are Apache 2.0, Nile-Chat-4B is under the Gemma license, and nothing here redistributes their weights.


## Status

The harness, the twenty cases and the scoring are finished and covered by 17 tests. The recorded run in this README was produced on a free Colab T4 with 4-bit loading, greedy decoding and `max_new_tokens=200`, one model at a time, and its per-case answers and scores are in `results/t4.json`. Re-running the notebook reproduces the scores on any T4.
