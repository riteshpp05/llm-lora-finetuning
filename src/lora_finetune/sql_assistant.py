"""Safe read-only SQLite execution and natural-language-to-SQL assistant CLI."""

from __future__ import annotations

import argparse
import re
import sqlite3
from pathlib import Path
from typing import Any

from lora_finetune.data import format_sql_example
from lora_finetune.modeling import generate_reply, load_inference_model

FORBIDDEN_SQL_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX)\b",
    re.IGNORECASE,
)
CODE_FENCE_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
LINE_COMMENT_RE = re.compile(r"--[^\r\n]*")
BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)

DEMO_SCHEMA_SQL = """CREATE TABLE products (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    price REAL NOT NULL,
    stock INTEGER NOT NULL
);"""


def extract_sql(raw_output: str) -> str:
    """Extract a single SQL string from raw LLM output."""
    text = raw_output.strip()
    fence_match = CODE_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()

    if text.lower().startswith("sql:"):
        text = text[4:].strip()
    return text


def validate_read_only_sql(sql: str) -> str:
    """Validate that SQL is a single read-only SELECT/WITH query."""
    cleaned = extract_sql(sql)
    no_comments = BLOCK_COMMENT_RE.sub(" ", LINE_COMMENT_RE.sub(" ", cleaned)).strip()
    if not no_comments:
        raise ValueError("Generated SQL is empty.")

    statement = no_comments.rstrip(";").strip()
    if ";" in statement:
        raise ValueError("Multiple SQL statements are not allowed.")

    upper = statement.upper()
    if not (upper.startswith("SELECT ") or upper.startswith("WITH ")):
        raise ValueError("Only read-only SELECT / WITH queries are allowed.")

    if FORBIDDEN_SQL_KEYWORDS.search(statement):
        raise ValueError("Query contains disallowed write or schema-modifying keywords.")

    return f"{statement};"


def check_sql_valid_for_schema(schema_sql: str, query_sql: str) -> tuple[bool, str | None]:
    """Compile a read-only SQL query against an in-memory SQLite schema."""
    try:
        safe_sql = validate_read_only_sql(query_sql)
    except ValueError as exc:
        return False, str(exc)

    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(schema_sql)
        conn.execute("PRAGMA query_only = ON;")
        conn.execute(f"EXPLAIN QUERY PLAN {safe_sql}")
        return True, None
    except sqlite3.Error as exc:
        return False, str(exc)
    finally:
        conn.close()


def seed_demo_connection() -> tuple[sqlite3.Connection, str]:
    """Create and seed an in-memory demo SQLite store database."""
    conn = sqlite3.connect(":memory:")
    conn.executescript(DEMO_SCHEMA_SQL)
    conn.executemany(
        "INSERT INTO products (id, name, category, price, stock) VALUES (?, ?, ?, ?, ?)",
        [
            (1, "Laptop Pro", "Electronics", 1200.0, 8),
            (2, "Wireless Mouse", "Electronics", 25.0, 45),
            (3, "Mechanical Keyboard", "Electronics", 95.0, 22),
            (4, "Standing Desk", "Furniture", 350.0, 12),
            (5, "Office Chair", "Furniture", 180.0, 20),
        ],
    )
    conn.commit()
    conn.execute("PRAGMA query_only = ON;")
    return conn, DEMO_SCHEMA_SQL


def read_sqlite_schema(conn: sqlite3.Connection) -> str:
    """Inspect CREATE TABLE statements from an open SQLite connection."""
    rows = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND sql IS NOT NULL ORDER BY name;"
    ).fetchall()
    return "\n\n".join(row[0] for row in rows)


def execute_read_only(conn: sqlite3.Connection, query_sql: str) -> tuple[list[str], list[tuple[Any, ...]]]:
    """Validate and execute a read-only SQL query against an open SQLite connection."""
    safe_sql = validate_read_only_sql(query_sql)
    cursor = conn.execute(safe_sql)
    columns = [desc[0] for desc in (cursor.description or [])]
    rows = cursor.fetchall()
    return columns, rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Query a SQLite database in natural language using a LoRA-tuned model."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Use the built-in in-memory demo DB.")
    source.add_argument("--db", type=Path, help="Path to an existing SQLite database file.")

    parser.add_argument("--question", type=str, help="Natural language question to answer.")
    parser.add_argument(
        "--sql",
        type=str,
        help="Run a direct read-only SQL query (skips loading an LLM; useful for offline checks).",
    )
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--dtype", default="float16")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.sql and not args.question:
        raise SystemExit("Provide either --question (with an LLM) or --sql (direct query).")

    if args.demo:
        conn, schema_sql = seed_demo_connection()
    else:
        db_path = args.db.resolve()
        if not db_path.exists():
            raise FileNotFoundError(f"Database file not found: {db_path}")
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        conn.execute("PRAGMA query_only = ON;")
        schema_sql = read_sqlite_schema(conn)

    try:
        if args.sql:
            raw_sql = args.sql
        else:
            model, tokenizer = load_inference_model(
                model_id=args.model_id,
                adapter_dir=args.adapter_dir,
                dtype=args.dtype,
            )
            messages = format_sql_example(context=schema_sql, question=args.question)["messages"]
            raw_sql = generate_reply(model, tokenizer, messages)

        safe_sql = validate_read_only_sql(raw_sql)
        columns, rows = execute_read_only(conn, safe_sql)
        print(f"SQL: {safe_sql}")
        if columns:
            print(" | ".join(columns))
            print("-" * max(20, len(" | ".join(columns))))
        for row in rows:
            print(" | ".join(str(v) for v in row))
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
