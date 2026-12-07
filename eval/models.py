"""The three Egyptian Arabic models this harness compares, and their loader."""
from __future__ import annotations

MODELS = {
    "karnak": {
        "label": "Karnak-6B",
        "repo": "Applied-Innovation-Center/Karnak-6B-v1.0",
        "params_b": 5.94,
        "license": "Apache 2.0",
        "origin": "MCIT Applied Innovation Center (Egypt)",
        "base": "Qwen/Qwen3-4B-Instruct-2507, depth-extended",
    },
    "nile": {
        "label": "Nile-Chat-4B",
        "repo": "MBZUAI-Paris/Nile-Chat-4B",
        "params_b": 3.88,
        "license": "Gemma",
        "origin": "MBZUAI France Lab",
        "base": "google/gemma-3-4b-pt, instruction-tuned on Egyptian dialect",
    },
    "fattah": {
        "label": "Fattah-2.5B",
        "repo": "belal212/Fattah-2.5B-preview",
        "params_b": 2.64,
        "license": "Apache 2.0",
        "origin": "independent release (belal212)",
        "base": "Qwen/Qwen3-1.7B-Base, depth-up scaled",
    },
}
DEFAULT_ORDER = ("karnak", "nile", "fattah")


def load_model(model_id: str, load_in_4bit: bool = True):
    """Load a chat model and its tokenizer, 4-bit on GPU by default."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    on_gpu = torch.cuda.is_available()
    kwargs: dict = {"low_cpu_mem_usage": True, "device_map": {"": 0} if on_gpu else "cpu"}
    if load_in_4bit and on_gpu:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        kwargs["dtype"] = torch.float16 if on_gpu else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    return tokenizer, model.eval()


def answer(tokenizer, model, prompt: str, max_new_tokens: int = 200) -> tuple[str, int]:
    """Greedy answer for one prompt. Returns the text and the number of new tokens."""
    import torch

    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    prompt_tokens = inputs["input_ids"].shape[1]
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = output[0][prompt_tokens:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip(), int(new_tokens.shape[0])
