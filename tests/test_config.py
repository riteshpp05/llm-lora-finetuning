"""Tests for YAML config parsing and validation."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from lora_finetune.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestConfig(unittest.TestCase):
    def test_shipped_configs_load(self) -> None:
        for name in ("qwen2.5-0.5b-sql.yaml", "qwen2.5-1.5b-sql.yaml"):
            cfg = load_config(REPO_ROOT / "configs" / name)
            self.assertGreater(cfg.lora.r, 0)
            self.assertTrue(cfg.training.fp16)
            self.assertFalse(cfg.training.bf16)

    def test_rejects_fp16_and_bf16_together(self) -> None:
        yaml_text = """
model:
  model_id: "Qwen/Qwen2.5-0.5B-Instruct"
training:
  fp16: true
  bf16: true
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.yaml"
            path.write_text(yaml_text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "cannot both be true"):
                load_config(path)

    def test_rejects_jsonl_without_data_files(self) -> None:
        yaml_text = """
dataset:
  source: "jsonl"
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad_data.yaml"
            path.write_text(yaml_text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "data_files is required"):
                load_config(path)

    def test_rejects_unknown_keys(self) -> None:
        yaml_text = """
lora:
  rank: 16
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "unknown.yaml"
            path.write_text(yaml_text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unknown keys"):
                load_config(path)


if __name__ == "__main__":
    unittest.main()
