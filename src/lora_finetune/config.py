"""Typed YAML configuration loading and validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_DTYPES = {"float16", "bfloat16", "float32", "auto"}
VALID_DATA_SOURCES = {"huggingface", "jsonl"}
DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


@dataclass
class ModelConfig:
    """Base model loading configuration."""

    model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    dtype: str = "float16"
    device_map: str = "auto"


@dataclass
class DatasetConfig:
    """Dataset source and chat formatting settings."""

    source: str = "huggingface"
    name: str = "b-mc2/sql-create-context"
    split: str = "train[:1100]"
    data_files: str | None = None
    test_size: int | float = 100
    seed: int = 42
    system_prompt: str = (
        "You are a SQL expert. Return ONLY the SQL query that answers the question "
        "using the given table schema. Do not include markdown or explanations."
    )


@dataclass
class LoraSettings:
    """PEFT LoRA adapter hyperparameters."""

    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    bias: str = "none"
    task_type: str = "CAUSAL_LM"
    target_modules: list[str] | str = field(
        default_factory=lambda: list(DEFAULT_TARGET_MODULES)
    )


@dataclass
class TrainingSettings:
    """SFTTrainer training hyperparameters."""

    output_dir: str = "outputs/qwen2.5-0.5b-sql"
    adapter_dir: str = "outputs/qwen2.5-0.5b-sql/adapter"
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    num_train_epochs: float = 2.0
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.05
    fp16: bool = True
    bf16: bool = False
    logging_steps: int = 25
    save_strategy: str = "no"
    max_length: int = 1024
    seed: int = 42


@dataclass
class PipelineConfig:
    """Top-level pipeline configuration."""

    model: ModelConfig = field(default_factory=ModelConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    lora: LoraSettings = field(default_factory=LoraSettings)
    training: TrainingSettings = field(default_factory=TrainingSettings)


def _merge_section(cls: type, raw: dict[str, Any] | None) -> Any:
    """Instantiate a config dataclass after rejecting unknown keys."""
    if raw is None:
        return cls()
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping for {cls.__name__}, got {type(raw).__name__}")
    valid_fields = set(cls.__dataclass_fields__.keys())
    unknown = set(raw.keys()) - valid_fields
    if unknown:
        raise ValueError(f"Unknown keys in {cls.__name__}: {sorted(unknown)}")
    return cls(**raw)


def validate_config(cfg: PipelineConfig) -> None:
    """Validate configuration constraints before starting training."""
    if not cfg.model.model_id.strip():
        raise ValueError("model.model_id must not be empty.")
    if cfg.model.dtype not in VALID_DTYPES:
        raise ValueError(f"model.dtype must be one of {sorted(VALID_DTYPES)}.")

    if cfg.dataset.source not in VALID_DATA_SOURCES:
        raise ValueError(
            f"dataset.source must be one of {sorted(VALID_DATA_SOURCES)}."
        )
    if cfg.dataset.source == "jsonl" and not cfg.dataset.data_files:
        raise ValueError("dataset.data_files is required when dataset.source == 'jsonl'.")
    if cfg.dataset.source == "huggingface" and not cfg.dataset.name:
        raise ValueError("dataset.name is required when dataset.source == 'huggingface'.")

    if isinstance(cfg.dataset.test_size, float) and not (0.0 < cfg.dataset.test_size < 1.0):
        raise ValueError("Float dataset.test_size must be between 0 and 1.")
    if isinstance(cfg.dataset.test_size, int) and cfg.dataset.test_size < 0:
        raise ValueError("Integer dataset.test_size must be >= 0.")

    if cfg.lora.r <= 0:
        raise ValueError("lora.r must be positive.")
    if cfg.lora.lora_alpha <= 0:
        raise ValueError("lora.lora_alpha must be positive.")
    if not (0.0 <= cfg.lora.lora_dropout < 1.0):
        raise ValueError("lora.lora_dropout must be in [0.0, 1.0).")
    if not cfg.lora.target_modules:
        raise ValueError("lora.target_modules must not be empty.")

    if cfg.training.fp16 and cfg.training.bf16:
        raise ValueError("training.fp16 and training.bf16 cannot both be true.")
    if cfg.training.per_device_train_batch_size <= 0:
        raise ValueError("training.per_device_train_batch_size must be positive.")
    if cfg.training.gradient_accumulation_steps <= 0:
        raise ValueError("training.gradient_accumulation_steps must be positive.")
    if cfg.training.num_train_epochs <= 0:
        raise ValueError("training.num_train_epochs must be positive.")
    if cfg.training.learning_rate <= 0:
        raise ValueError("training.learning_rate must be positive.")
    if cfg.training.max_length <= 0:
        raise ValueError("training.max_length must be positive.")


def load_config(path: str | Path) -> PipelineConfig:
    """Load and validate a YAML pipeline configuration file."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a YAML mapping: {config_path}")

    allowed_sections = {"model", "dataset", "lora", "training"}
    unknown_sections = set(raw.keys()) - allowed_sections
    if unknown_sections:
        raise ValueError(f"Unknown top-level sections: {sorted(unknown_sections)}")

    cfg = PipelineConfig(
        model=_merge_section(ModelConfig, raw.get("model")),
        dataset=_merge_section(DatasetConfig, raw.get("dataset")),
        lora=_merge_section(LoraSettings, raw.get("lora")),
        training=_merge_section(TrainingSettings, raw.get("training")),
    )
    validate_config(cfg)
    return cfg


def apply_jsonl_override(cfg: PipelineConfig, data_jsonl: Path | None) -> None:
    """Switch dataset config to a local JSONL file with a safe fractional test split."""
    if data_jsonl is None:
        return
    if cfg.dataset.source != "jsonl" and isinstance(cfg.dataset.test_size, int):
        cfg.dataset.test_size = 0.1
    cfg.dataset.source = "jsonl"
    cfg.dataset.data_files = str(data_jsonl)
