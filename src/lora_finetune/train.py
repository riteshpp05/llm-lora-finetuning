"""LoRA fine-tuning CLI entrypoint using TRL SFTTrainer."""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path
from typing import Any

from lora_finetune.config import PipelineConfig, load_config
from lora_finetune.data import prepare_datasets
from lora_finetune.modeling import attach_lora, load_base_model, load_tokenizer, merge_and_save


def build_sft_config(cfg: PipelineConfig, sft_config_cls: type) -> Any:
    """Build SFTConfig compatible across TRL versions (`max_length` vs `max_seq_length`)."""
    params = set(inspect.signature(sft_config_cls.__init__).parameters.keys())
    kwargs: dict[str, Any] = {
        "output_dir": cfg.training.output_dir,
        "per_device_train_batch_size": cfg.training.per_device_train_batch_size,
        "gradient_accumulation_steps": cfg.training.gradient_accumulation_steps,
        "num_train_epochs": cfg.training.num_train_epochs,
        "learning_rate": cfg.training.learning_rate,
        "warmup_ratio": cfg.training.warmup_ratio,
        "fp16": cfg.training.fp16,
        "bf16": cfg.training.bf16,
        "logging_steps": cfg.training.logging_steps,
        "save_strategy": cfg.training.save_strategy,
        "seed": cfg.training.seed,
        "report_to": "none",
    }
    if "max_length" in params:
        kwargs["max_length"] = cfg.training.max_length
    elif "max_seq_length" in params:
        kwargs["max_seq_length"] = cfg.training.max_length

    filtered = {k: v for k, v in kwargs.items() if k in params}
    return sft_config_cls(**filtered)


def run_training(cfg: PipelineConfig, merge_dir: str | None = None) -> Path:
    """Execute LoRA supervised fine-tuning and save the trained adapter."""
    try:
        import torch
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        raise RuntimeError(
            "Training dependencies (torch, trl) are required. "
            "Install them with: pip install -r requirements.txt"
        ) from exc

    if not torch.cuda.is_available():
        print("Warning: CUDA GPU not detected. Training on CPU will be slow.")
        if cfg.training.fp16 or cfg.training.bf16:
            print("Disabling fp16/bf16 on CPU and using float32.")
            cfg.training.fp16 = False
            cfg.training.bf16 = False
            cfg.model.dtype = "float32"
    elif cfg.training.bf16:
        major, _ = torch.cuda.get_device_capability(0)
        if major < 8:
            raise RuntimeError(
                "This GPU does not natively support bf16 (compute capability < 8.0, e.g. T4). "
                "Set training.fp16: true and training.bf16: false."
            )

    train_dataset, _ = prepare_datasets(cfg.dataset)
    tokenizer = load_tokenizer(cfg.model.model_id, padding_side="right")
    base_model = load_base_model(
        cfg.model.model_id,
        dtype=cfg.model.dtype,
        device_map=cfg.model.device_map,
    )

    peft_model = attach_lora(base_model, cfg.lora)
    peft_model.print_trainable_parameters()
    peft_model.config.use_cache = False

    sft_config = build_sft_config(cfg, SFTConfig)
    trainer_params = set(inspect.signature(SFTTrainer.__init__).parameters.keys())
    trainer_kwargs: dict[str, Any] = {
        "model": peft_model,
        "args": sft_config,
        "train_dataset": train_dataset,
    }
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)
    trainer.train()

    adapter_path = Path(cfg.training.adapter_dir)
    adapter_path.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(adapter_path))
    tokenizer.save_pretrained(str(adapter_path))
    print(f"Saved LoRA adapter to: {adapter_path}")

    if merge_dir:
        merge_and_save(
            base_model_id=cfg.model.model_id,
            adapter_dir=adapter_path,
            output_dir=merge_dir,
            dtype=cfg.model.dtype,
        )
        print(f"Saved merged model to: {merge_dir}")

    return adapter_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fine-tune a small LLM with LoRA.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/qwen2.5-0.5b-sql.yaml"),
        help="Path to YAML pipeline configuration.",
    )
    parser.add_argument("--model-id", type=str, default=None, help="Override base model ID.")
    parser.add_argument("--epochs", type=float, default=None, help="Override training epochs.")
    parser.add_argument("--data-jsonl", type=Path, default=None, help="Train on a local JSONL file.")
    parser.add_argument(
        "--merge-to",
        type=str,
        default=None,
        help="Optional directory to save a merged standalone model after training.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    if args.model_id:
        cfg.model.model_id = args.model_id
    if args.epochs is not None:
        cfg.training.num_train_epochs = args.epochs
    if args.data_jsonl is not None:
        cfg.dataset.source = "jsonl"
        cfg.dataset.data_files = str(args.data_jsonl)
    run_training(cfg, merge_dir=args.merge_to)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
