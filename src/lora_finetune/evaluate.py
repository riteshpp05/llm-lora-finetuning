"""Before-vs-after evaluation for base model vs. LoRA-adapted model."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from lora_finetune.config import apply_jsonl_override, load_config
from lora_finetune.data import parse_sql_user_prompt, prepare_datasets
from lora_finetune.modeling import generate_reply, load_inference_model
from lora_finetune.sql_assistant import check_sql_valid_for_schema, extract_sql

WHITESPACE_RE = re.compile(r"\s+")


def normalize_sql(sql: str) -> str:
    """Normalize whitespace, trailing semicolons, and casing for exact comparison."""
    cleaned = extract_sql(sql).rstrip(";").strip()
    return WHITESPACE_RE.sub(" ", cleaned).lower()


def evaluate_model(
    model_id: str,
    adapter_dir: Path | None,
    test_dataset,
    limit: int,
    dtype: str,
) -> dict[str, float | int]:
    """Run greedy SQL generation on unseen test examples and measure accuracy/validity."""
    model, tokenizer = load_inference_model(
        model_id=model_id,
        adapter_dir=adapter_dir,
        dtype=dtype,
    )
    sample_count = min(limit, len(test_dataset))
    exact_matches = 0
    valid_sql_count = 0

    for idx in range(sample_count):
        messages = test_dataset[idx]["messages"]
        prompt_messages = [m for m in messages if m["role"] != "assistant"]
        expected = next(m["content"] for m in reversed(messages) if m["role"] == "assistant")

        prediction = generate_reply(model, tokenizer, prompt_messages)
        if normalize_sql(prediction) == normalize_sql(expected):
            exact_matches += 1

        user_content = next(m["content"] for m in prompt_messages if m["role"] == "user")
        try:
            schema, _ = parse_sql_user_prompt(user_content)
            is_valid, _ = check_sql_valid_for_schema(schema, prediction)
            if is_valid:
                valid_sql_count += 1
        except ValueError:
            pass

    return {
        "samples": sample_count,
        "exact_match": exact_matches,
        "exact_match_rate": round(exact_matches / max(1, sample_count), 4),
        "valid_sql": valid_sql_count,
        "valid_sql_rate": round(valid_sql_count / max(1, sample_count), 4),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare base model and trained LoRA adapter on unseen test split."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/qwen2.5-0.5b-sql.yaml"),
        help="Path to YAML pipeline configuration.",
    )
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=None,
        help="Trained LoRA adapter directory (defaults to training.adapter_dir from config).",
    )
    parser.add_argument(
        "--data-jsonl",
        type=Path,
        default=None,
        help="Optional local JSONL dataset override.",
    )
    parser.add_argument("--limit", type=int, default=25, help="Number of unseen rows to evaluate.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    apply_jsonl_override(cfg, args.data_jsonl)
    _, test_dataset = prepare_datasets(cfg.dataset)
    if test_dataset is None or len(test_dataset) == 0:
        raise SystemExit("No test split available. Set dataset.test_size > 0 in config.")

    adapter_dir = args.adapter_dir or Path(cfg.training.adapter_dir)
    if not adapter_dir.exists():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_dir}")

    before = evaluate_model(
        model_id=cfg.model.model_id,
        adapter_dir=None,
        test_dataset=test_dataset,
        limit=args.limit,
        dtype=cfg.model.dtype,
    )
    after = evaluate_model(
        model_id=cfg.model.model_id,
        adapter_dir=adapter_dir,
        test_dataset=test_dataset,
        limit=args.limit,
        dtype=cfg.model.dtype,
    )

    print("Base model :", before)
    print("LoRA model :", after)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
