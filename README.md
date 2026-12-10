# llm-lora-finetuning

[![CI](https://github.com/riteshpp05/llm-lora-finetuning/actions/workflows/ci.yml/badge.svg)](https://github.com/riteshpp05/llm-lora-finetuning/actions/workflows/ci.yml)

End-to-end LoRA fine-tuning pipeline for small open-weight language models (`Qwen2.5-0.5B-Instruct`, `Qwen2.5-1.5B-Instruct`), built around a practical Text-to-SQL and read-only SQLite execution workflow.

The main design choice here is keeping responsibilities split cleanly:

- **LoRA fine-tuning** teaches the model how to translate a table schema and natural-language question into valid SQL.
- **SQLite / your database** stays the source of truth for actual rows and numbers, so the model does not hallucinate changing records.

Runs comfortably on free single-GPU environments such as **Google Colab (T4 16 GB)** and **Kaggle Notebooks (T4 x2)**.

![How This Text-to-SQL LoRA Project Works](docs/architecture.jpg)

---

## Project Layout

```text
llm-lora-finetuning/
├── configs/
│   ├── custom-jsonl.yaml       # Custom company/financial JSONL dataset template
│   ├── qwen2.5-0.5b-sql.yaml   # Fast baseline config (~2-4 min on T4)
│   └── qwen2.5-1.5b-sql.yaml   # Higher-accuracy SQL config (~6-10 min on T4)
├── data/
│   └── sample_custom.jsonl     # Example custom chat-messages dataset
├── notebooks/
│   └── lora_sql_starter.ipynb  # Ready-to-upload Colab / Kaggle notebook
├── src/lora_finetune/
│   ├── config.py               # YAML config schema & validation
│   ├── data.py                 # HF & JSONL loaders, schema/chat formatting
│   ├── modeling.py             # Base model loading, LoRA wrapping, inference & merge
│   ├── train.py                # SFTTrainer LoRA training CLI
│   ├── evaluate.py             # Before-vs-after exact match & SQL validity eval
│   └── sql_assistant.py        # Read-only SQL guard & SQLite query runner
├── tests/
│   ├── test_config.py
│   ├── test_data.py
│   └── test_sql_assistant.py
├── pyproject.toml
└── requirements.txt
```

---

## Quickstart (Free Google Colab / Kaggle)

If you do not have a local NVIDIA GPU, start with the notebook:

1. Upload `notebooks/lora_sql_starter.ipynb` to [Google Colab](https://colab.research.google.com) (or Kaggle).
2. Switch runtime to **T4 GPU** (`Runtime -> Change runtime type -> T4 GPU`).
3. Run all cells in order. The notebook loads `Qwen/Qwen2.5-0.5B-Instruct`, evaluates 3 unseen schemas before training, trains a LoRA adapter on 1,000 rows from `b-mc2/sql-create-context`, compares before-vs-after outputs, and runs the generated SQL against an in-memory SQLite table.

---

## CLI Workflow (GPU Environment)

### 1. Install

```bash
pip install -r requirements.txt
pip install -e .
```

### 2. Train a LoRA Adapter

Using the 0.5B starter config:

```bash
python -m lora_finetune.train --config configs/qwen2.5-0.5b-sql.yaml
```

Step up to the 1.5B config once the pipeline runs cleanly:

```bash
python -m lora_finetune.train --config configs/qwen2.5-1.5b-sql.yaml
```

Train on your own `.jsonl` file and optionally save a merged standalone model:

```bash
python -m lora_finetune.train \
  --config configs/custom-jsonl.yaml \
  --data-jsonl data/sample_custom.jsonl \
  --epochs 3 \
  --merge-to outputs/qwen2.5-1.5b-merged
```

### 3. Evaluate Before vs. After Training

Compares the raw base model against the trained LoRA adapter on the held-out test split, measuring both normalized exact SQL match and SQLite `EXPLAIN QUERY PLAN` schema validity:

```bash
python -m lora_finetune.evaluate \
  --config configs/qwen2.5-0.5b-sql.yaml \
  --limit 50
```

### 4. Query a Database Safely

Queries go through `validate_read_only_sql` (rejecting non-`SELECT`/`WITH` statements, multi-statement queries, and write keywords) and SQLite read-only mode (`PRAGMA query_only = ON` / `?mode=ro`).

Run against the built-in demo store database with a trained adapter:

```bash
python -m lora_finetune.sql_assistant \
  --demo \
  --model-id Qwen/Qwen2.5-0.5B-Instruct \
  --adapter-dir outputs/qwen2.5-0.5b-sql/adapter \
  --question "What are the names and prices of all Electronics products?"
```

Or point to your own `.db` file:

```bash
python -m lora_finetune.sql_assistant \
  --db path/to/app.db \
  --model-id Qwen/Qwen2.5-1.5B-Instruct \
  --adapter-dir outputs/qwen2.5-1.5b-sql/adapter \
  --question "How many orders were placed last month?"
```

You can also test the SQLite guard and demo DB locally without loading any LLM:

```bash
python -m lora_finetune.sql_assistant \
  --demo \
  --sql "SELECT name, price FROM products WHERE category = 'Electronics';"
```

---

## Custom Dataset Format (`.jsonl`)

Each line in a custom dataset must be a JSON object with a `messages` list using `system`, `user`, and `assistant` roles (see `data/sample_custom.jsonl`):

```json
{"messages": [{"role": "system", "content": "You are a SQL expert. Return ONLY the SQL query..."}, {"role": "user", "content": "Schema:\nCREATE TABLE products (...);\n\nQuestion: List Electronics items."}, {"role": "assistant", "content": "SELECT name, price FROM products WHERE category = 'Electronics';"}]}
```

---

## Architecture & T4 GPU Notes

- **Target layers:** Both configs attach LoRA (`r=16`, `lora_alpha=32`) to the decoder attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and MLP projections (`gate_proj`, `up_proj`, `down_proj`).
- **T4 `fp16` precision:** NVIDIA T4 GPUs (Turing, compute capability 7.5) accelerate `fp16` rather than `bf16`. `attach_lora` loads frozen base weights in `float16` while keeping trainable LoRA adapter weights in `float32` so PyTorch AMP gradient scaling (`fp16=True`) runs without `Attempting to unscale FP16 gradients` errors.

---

## Running Local Tests

The configuration parser, dataset/JSONL validator, and SQL read-only execution tests run purely on CPU without requiring `torch` or CUDA:

```bash
# Windows PowerShell
$env:PYTHONPATH="src"; python -m unittest discover -s tests -v

# Linux / macOS
PYTHONPATH=src python -m unittest discover -s tests -v
```
