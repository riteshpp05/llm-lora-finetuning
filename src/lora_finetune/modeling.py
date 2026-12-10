"""Model loading, LoRA attachment, generation, and adapter merging helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from lora_finetune.config import LoraSettings


def _require_ml_deps() -> tuple[Any, Any, Any, Any, Any]:
    """Import ML runtime packages lazily so config/data tests stay lightweight."""
    try:
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "ML dependencies (torch, transformers, peft) are required for training "
            "or model inference. Install them with: pip install -r requirements.txt"
        ) from exc
    return torch, AutoModelForCausalLM, AutoTokenizer, LoraConfig, (PeftModel, get_peft_model)


def resolve_torch_dtype(dtype_name: str) -> Any:
    """Map string dtype config to a PyTorch dtype or `'auto'`."""
    torch, *_ = _require_ml_deps()
    if dtype_name == "auto":
        return "auto"
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_name}")
    return mapping[dtype_name]


def load_tokenizer(model_id: str, padding_side: str = "right") -> Any:
    """Load a Hugging Face tokenizer with a safe pad token fallback."""
    _, _, AutoTokenizer, *_ = _require_ml_deps()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = padding_side
    return tokenizer


def load_base_model(
    model_id: str,
    dtype: str = "float16",
    device_map: str | None = "auto",
) -> Any:
    """Load a pretrained causal LM base model."""
    _, AutoModelForCausalLM, *_ = _require_ml_deps()
    return AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=resolve_torch_dtype(dtype),
        device_map=device_map,
    )


def attach_lora(base_model: Any, lora_cfg: LoraSettings) -> Any:
    """Wrap a base model with LoRA adapters and keep trainable weights in float32."""
    _, _, _, LoraConfig, (_, get_peft_model) = _require_ml_deps()

    peft_config = LoraConfig(
        r=lora_cfg.r,
        lora_alpha=lora_cfg.lora_alpha,
        lora_dropout=lora_cfg.lora_dropout,
        bias=lora_cfg.bias,
        task_type=lora_cfg.task_type,
        target_modules=lora_cfg.target_modules,
    )
    peft_model = get_peft_model(base_model, peft_config)

    # Keep trainable LoRA weights in FP32 so FP16 GradScaler works cleanly on T4 GPUs.
    for param in peft_model.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    return peft_model


def load_inference_model(
    model_id: str,
    adapter_dir: str | Path | None = None,
    dtype: str = "float16",
    device_map: str | None = "auto",
) -> tuple[Any, Any]:
    """Load a base model and optionally mount a saved LoRA adapter for inference."""
    torch, _, _, _, (PeftModel, _) = _require_ml_deps()
    if not torch.cuda.is_available():
        if dtype == "float16":
            dtype = "float32"
        if device_map == "auto":
            device_map = None

    tokenizer = load_tokenizer(model_id, padding_side="left")
    model = load_base_model(model_id, dtype=dtype, device_map=device_map)
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()
    return model, tokenizer


def generate_reply(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    max_new_tokens: int = 160,
) -> str:
    """Generate a deterministic greedy reply from chat messages."""
    torch, *_ = _require_ml_deps()
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    generated_tokens = outputs[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()


def merge_and_save(
    base_model_id: str,
    adapter_dir: str | Path,
    output_dir: str | Path,
    dtype: str = "float16",
) -> None:
    """Merge a trained LoRA adapter into the base model and save standalone weights."""
    _, _, _, _, (PeftModel, _) = _require_ml_deps()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer(base_model_id, padding_side="right")
    base_model = load_base_model(base_model_id, dtype=dtype, device_map="auto")
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged_model = peft_model.merge_and_unload()
    merged_model.save_pretrained(str(out_path))
    tokenizer.save_pretrained(str(out_path))
