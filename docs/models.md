# The three models

All three are chat models with an instruct tuning and a chat template that takes `[{"role": "user", "content": ...}]`. None of them needs an API key or a Hugging Face login: the repositories are public and ungated.

| Key | Model | Parameters | License | Base | Trained for Egyptian by |
| --- | --- | --- | --- | --- | --- |
| `karnak` | `Applied-Innovation-Center/Karnak-6B-v1.0` | 5.94B | Apache 2.0 | Qwen/Qwen3-4B-Instruct-2507, depth-extended to about 6B | MCIT Applied Innovation Center, Egypt |
| `nile` | `MBZUAI-Paris/Nile-Chat-4B` | 3.88B | Gemma | google/gemma-3-4b-pt, instruction-tuned on Egyptian dialect | MBZUAI France Lab, as part of the Jais project |
| `fattah` | `belal212/Fattah-2.5B-preview` | 2.64B | Apache 2.0 | Qwen/Qwen3-1.7B-Base, depth-up scaled from 28 to 40 layers | independent release |

Parameter counts are the tensor totals in each repository's safetensors index.

## Karnak-6B

The model this harness is built around: an Egyptian national model from the Ministry of Communications and Information Technology's Applied Innovation Center. Its card describes a Qwen3-4B-Instruct-2507 base extended in depth, an Arabic-optimised tokenizer, and a safe context of 20,000 tokens. It is the free, smaller member of the Karnak family; the 40B version needs two 80 GB GPUs and is out of reach of a Colab T4.

* 4-bit NF4 weights take about 3.5 GB, so it fits a 16 GB T4 with room for the KV cache.
* Chat template lives in `chat_template.jinja` in the repository; the loader uses it through `apply_chat_template` with no extra arguments.
* The card suggests `trust_remote_code=True`. The architecture (`Qwen3ForCausalLM`) is native in the Transformers version this repo requires, so the loader does not execute repository code.

## Nile-Chat-4B

Built by MBZUAI France Lab on Gemma-3-4B, tuned on the Egyptian-SFT-Mixture and designed for both scripts Egyptians write in: Arabic script and Latin-script Arabizi. That makes it the natural baseline for the Arabizi half of this benchmark.

* 4-bit weights take about 2.3 GB.
* Gemma chat template, handled by `apply_chat_template`; no system prompt is sent.
* The Gemma license applies to the weights. Nothing here redistributes them; the harness downloads them from Hugging Face at run time.

## Fattah-2.5B

An independent Egyptian model, also built by depth scaling a small Qwen3 base and then training on Egyptian data (the card describes continual pre-training over an 8.59B-token Egyptian corpus and 400K instruction pairs). At 2.64B parameters it is the cheapest of the three and shows what a small, dialect-focused model can do on the same prompts.

* 4-bit weights take about 1.6 GB.
* Qwen3 chat template, handled by `apply_chat_template`.
* The published card is the pre-DPO preview, which the card itself flags for factual accuracy, so a low score on the honesty case is expected rather than surprising.

## How they are run here

The same code path for all three (`eval/models.py`):

1. `AutoTokenizer.from_pretrained`, pad token set to the EOS token when the tokenizer has none.
2. `AutoModelForCausalLM.from_pretrained` with a 4-bit NF4 config on GPU, `device_map={"": 0}`, float16 compute. `--no-4bit` loads float16 weights instead.
3. One user turn, no system prompt, `apply_chat_template(..., add_generation_prompt=True)`.
4. `model.generate(..., max_new_tokens=200, do_sample=False)`: greedy, so a re-run on the same hardware reproduces the same text.

Models are loaded one at a time and freed before the next, which is what keeps the run inside a 16 GB T4.
