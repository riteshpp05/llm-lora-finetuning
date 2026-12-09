"""Tests for dataset formatting and JSONL validation."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from lora_finetune.data import (
    format_sql_example,
    load_jsonl_records,
    parse_sql_user_prompt,
    resolve_split_test_size,
    validate_messages_record,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestData(unittest.TestCase):
    def test_format_and_parse_roundtrip(self) -> None:
        schema = "CREATE TABLE users (id INTEGER, name TEXT);"
        question = "List all user names."
        row = format_sql_example(schema, question, "SELECT name FROM users;")
        self.assertEqual(len(row["messages"]), 3)
        parsed_schema, parsed_q = parse_sql_user_prompt(row["messages"][1]["content"])
        self.assertEqual(parsed_schema, schema)
        self.assertEqual(parsed_q, question)

    def test_sample_jsonl_loads_cleanly(self) -> None:
        records = load_jsonl_records(REPO_ROOT / "data" / "sample_custom.jsonl")
        self.assertGreaterEqual(len(records), 4)
        for rec in records:
            self.assertEqual(rec["messages"][-1]["role"], "assistant")

    def test_rejects_missing_assistant_turn(self) -> None:
        bad = {"messages": [{"role": "user", "content": "Hello"}, {"role": "user", "content": "Hi"}]}
        with self.assertRaisesRegex(ValueError, "assistant"):
            validate_messages_record(bad)

    def test_rejects_bad_json_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.jsonl"
            path.write_text("{not valid json}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid JSON on line 1"):
                load_jsonl_records(path)

    def test_resolve_split_test_size_handles_small_datasets(self) -> None:
        self.assertIsNone(resolve_split_test_size(1, 0.1))
        self.assertIsNone(resolve_split_test_size(4, 100))
        self.assertEqual(resolve_split_test_size(50, 100), 0.1)
        self.assertEqual(resolve_split_test_size(50, 10), 10)
        self.assertEqual(resolve_split_test_size(20, 0.1), 0.1)


if __name__ == "__main__":
    unittest.main()
