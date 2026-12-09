"""Dataset loading, validation, and chat-message formatting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from lora_finetune.config import DatasetConfig

VALID_ROLES = {"system", "user", "assistant"}


def format_sql_example(
    context: str,
    question: str,
    answer: str | None = None,
    system_prompt: str = (
        "You are a SQL expert. Return ONLY the SQL query that answers the question "
        "using the given table schema. Do not include markdown or explanations."
    ),
) -> dict[str, list[dict[str, str]]]:
    """Build a standard chat `messages` record for Text-to-SQL training or inference."""
    messages = [
        {"role": "system", "content": system_prompt.strip()},
        {
            "role": "user",
            "content": f"Schema:\n{context.strip()}\n\nQuestion: {question.strip()}",
        },
    ]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer.strip()})
    return {"messages": messages}


def parse_sql_user_prompt(user_content: str) -> tuple[str, str]:
    """Recover `(schema, question)` from a formatted SQL user prompt."""
    if "\n\nQuestion: " not in user_content:
        raise ValueError("Prompt does not contain expected '\\n\\nQuestion: ' delimiter.")
    schema_part, question = user_content.split("\n\nQuestion: ", 1)
    if schema_part.startswith("Schema:\n"):
        schema_part = schema_part[len("Schema:\n") :]
    return schema_part.strip(), question.strip()


def validate_messages_record(record: Any, index: int = 0) -> dict[str, list[dict[str, str]]]:
    """Validate that a dataset row uses the standard chat `messages` schema."""
    if not isinstance(record, dict) or "messages" not in record:
        raise ValueError(f"Record {index} must be a JSON object with a 'messages' key.")

    messages = record["messages"]
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError(f"Record {index} must contain at least 2 messages.")

    cleaned: list[dict[str, str]] = []
    for turn_idx, turn in enumerate(messages):
        if not isinstance(turn, dict):
            raise ValueError(f"Record {index} turn {turn_idx} must be an object.")
        role = turn.get("role")
        content = turn.get("content")
        if role not in VALID_ROLES:
            raise ValueError(
                f"Record {index} turn {turn_idx} has invalid role {role!r}; "
                f"expected one of {sorted(VALID_ROLES)}."
            )
        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                f"Record {index} turn {turn_idx} must have non-empty string 'content'."
            )
        cleaned.append({"role": role, "content": content})

    if not any(m["role"] == "assistant" for m in cleaned):
        raise ValueError(f"Record {index} must include at least one 'assistant' turn.")
    return {"messages": cleaned}


def load_jsonl_records(path: str | Path) -> list[dict[str, list[dict[str, str]]]]:
    """Read and validate chat records from a `.jsonl` file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"JSONL dataset file not found: {file_path}")

    records: list[dict[str, list[dict[str, str]]]] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_no} of {file_path}: {exc}"
                ) from exc
            records.append(validate_messages_record(parsed, index=line_no))

    if not records:
        raise ValueError(f"JSONL dataset file is empty: {file_path}")
    return records


def prepare_datasets(cfg: DatasetConfig) -> tuple[Any, Any | None]:
    """Load, normalize to `messages` format, and optionally split train/test datasets."""
    try:
        from datasets import Dataset, load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The 'datasets' package is required. Install dependencies with: "
            "pip install -r requirements.txt"
        ) from exc

    if cfg.source == "jsonl":
        assert cfg.data_files is not None
        records = load_jsonl_records(cfg.data_files)
        dataset = Dataset.from_list(records)
    else:
        raw = load_dataset(cfg.name, split=cfg.split)
        columns = set(raw.column_names)
        if "messages" in columns:
            dataset = raw.map(
                lambda row: validate_messages_record({"messages": row["messages"]}),
                remove_columns=[c for c in raw.column_names if c != "messages"],
            )
        elif {"context", "question", "answer"}.issubset(columns):
            dataset = raw.map(
                lambda row: format_sql_example(
                    context=row["context"],
                    question=row["question"],
                    answer=row["answer"],
                    system_prompt=cfg.system_prompt,
                ),
                remove_columns=raw.column_names,
            )
        else:
            raise ValueError(
                f"Unsupported dataset columns {sorted(columns)} in {cfg.name}. "
                "Expected 'messages' or ('context', 'question', 'answer')."
            )

    if cfg.test_size and len(dataset) > 1:
        splits = dataset.train_test_split(test_size=cfg.test_size, seed=cfg.seed)
        return splits["train"], splits["test"]
    return dataset, None
