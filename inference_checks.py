"""Shared safeguards for the maintained and corrected legacy engines."""


def encode_batch(tokenizer, model, prompts, max_new_tokens):
    """Check the actual padded input before moving it to the inference device."""
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=False)
    width = inputs["input_ids"].shape[1]
    config = getattr(model, "config", None)
    text_config = getattr(config, "text_config", config)
    context = getattr(text_config, "max_position_embeddings", None)
    tokenizer_limit = getattr(tokenizer, "model_max_length", None)
    if tokenizer_limit and width > tokenizer_limit:
        raise ValueError("Prompt exceeds tokenizer limit; refusing to truncate")
    if context and width + max_new_tokens > context:
        raise ValueError("Prompt plus generation budget exceeds model context")
    return inputs.to(model.device)


def require_gpu_model(model, model_key):
    """A GPU smoke pass requires the selected family and CUDA-resident weights."""
    families = {
        "gpt-oss-20b": {"gpt_oss"},
        "DeepSeek-R1-Distill-Qwen-32B": {"qwen2"},
        "medgemma-27b-text-it": {"gemma3", "gemma3_text"},
    }
    if model.config.model_type not in families[model_key]:
        raise ValueError("Unexpected model family for selected profile")
    if model.device.type != "cuda" or any(p.device.type != "cuda" for p in model.parameters()):
        raise RuntimeError("GPU check requires CUDA model weights without CPU or disk offload")
