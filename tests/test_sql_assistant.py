"""Tests for SQL extraction, read-only guards, and SQLite execution."""

from __future__ import annotations

import unittest

from lora_finetune.sql_assistant import (
    DEMO_SCHEMA_SQL,
    check_sql_valid_for_schema,
    execute_read_only,
    extract_sql,
    seed_demo_connection,
    validate_read_only_sql,
)


class TestSqlAssistant(unittest.TestCase):
    def test_extracts_fenced_sql(self) -> None:
        raw = "```sql\nSELECT name, price FROM products;\n```"
        self.assertEqual(extract_sql(raw), "SELECT name, price FROM products;")

    def test_rejects_mutating_and_multi_statement_sql(self) -> None:
        unsafe_queries = [
            "DROP TABLE products;",
            "DELETE FROM products WHERE id = 1;",
            "SELECT * FROM products; DROP TABLE products;",
            "/* sneaky */ INSERT INTO products VALUES (9, 'x', 'y', 1, 1);",
            "PRAGMA table_info(products);",
        ]
        for query in unsafe_queries:
            with self.subTest(query=query):
                with self.assertRaises(ValueError):
                    validate_read_only_sql(query)

    def test_allows_cte_select_and_column_names_with_create_prefix(self) -> None:
        sql = "WITH top AS (SELECT name, created_at FROM products) SELECT * FROM top;"
        validated = validate_read_only_sql(sql)
        self.assertTrue(validated.startswith("WITH top AS"))

    def test_schema_validation_catches_unknown_column(self) -> None:
        ok, err = check_sql_valid_for_schema(
            DEMO_SCHEMA_SQL, "SELECT name, price FROM products WHERE category = 'Electronics';"
        )
        self.assertTrue(ok, msg=err)

        bad_ok, bad_err = check_sql_valid_for_schema(
            DEMO_SCHEMA_SQL, "SELECT nonexistent_col FROM products;"
        )
        self.assertFalse(bad_ok)
        self.assertIsNotNone(bad_err)

    def test_demo_database_query(self) -> None:
        conn, _ = seed_demo_connection()
        try:
            cols, rows = execute_read_only(
                conn, "SELECT name, price FROM products WHERE category = 'Electronics' ORDER BY id;"
            )
            self.assertEqual(cols, ["name", "price"])
            self.assertEqual(
                rows,
                [
                    ("Laptop Pro", 1200.0),
                    ("Wireless Mouse", 25.0),
                    ("Mechanical Keyboard", 95.0),
                ],
            )
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
