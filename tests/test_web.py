"""Unit tests for the FastAPI Text-to-SQL web playground."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import tempfile
import unittest

from fastapi.testclient import TestClient

from lora_finetune.web import DbManager, SqlModelRunner, create_app


class TestWebApp(unittest.TestCase):
    def _make_client(self, generate_fn=None) -> TestClient:
        if generate_fn is None:
            generate_fn = lambda schema, q, use_adapter: (
                "SELECT name, price FROM products WHERE category = 'Electronics';"
                if use_adapter
                else "SELECT * FROM products;"
            )
        runner = SqlModelRunner(
            model_id="Qwen/Qwen2.5-0.5B-Instruct",
            adapter_dir=Path("outputs/qwen2.5-0.5b-sql/adapter"),
            generate_fn=generate_fn,
        )
        app = create_app(runner=runner, db_manager=DbManager(), preload=False)
        return TestClient(app)

    def test_index_and_info_return_demo_schema(self) -> None:
        with self._make_client() as client:
            page = client.get("/")
            self.assertEqual(page.status_code, 200)
            self.assertIn("SQL Assistant", page.text)

            info = client.get("/api/info")
            self.assertEqual(info.status_code, 200)
            payload = info.json()
            self.assertEqual(payload["db_label"], "Demo Store DB")
            self.assertEqual(payload["tables"][0]["name"], "products")
            self.assertEqual(len(payload["tables"][0]["rows"]), 5)

    def test_query_compare_and_unsafe_sql_handling(self) -> None:
        with self._make_client() as client:
            res = client.post(
                "/api/query",
                json={"question": "List Electronics prices", "mode": "compare"},
            )
            self.assertEqual(res.status_code, 200)
            results = res.json()["results"]
            self.assertEqual(len(results), 2)
            self.assertEqual(results[0]["row_count"], 3)
            self.assertEqual(results[1]["row_count"], 5)

        with self._make_client(lambda *_: "DROP TABLE products;") as bad_client:
            res = bad_client.post("/api/query", json={"question": "Drop it", "mode": "lora"})
            self.assertEqual(res.status_code, 200)
            result = res.json()["results"][0]
            self.assertIsNotNone(result["error"])
            self.assertEqual(result["rows"], [])

    def test_upload_custom_sqlite_and_reject_invalid_file(self) -> None:
        with self._make_client() as client:
            bad = client.post(
                "/api/db/upload",
                headers={"x-filename": "not_a_db.db"},
                content=b"plain text not sqlite",
            )
            self.assertEqual(bad.status_code, 400)

            with tempfile.TemporaryDirectory() as tmp:
                db_path = Path(tmp) / "sales.db"
                conn = sqlite3.connect(db_path)
                conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, item TEXT, total REAL);")
                conn.execute("INSERT INTO orders VALUES (1, 'Monitor', 299.5);")
                conn.commit()
                conn.close()

                up = client.post(
                    "/api/db/upload",
                    headers={"x-filename": "sales.db"},
                    content=db_path.read_bytes(),
                )
                self.assertEqual(up.status_code, 200)
                info = up.json()
                self.assertEqual(info["db_label"], "sales.db")
                self.assertFalse(info["is_demo"])
                self.assertEqual(info["tables"][0]["name"], "orders")

                demo = client.post("/api/db/demo")
                self.assertEqual(demo.status_code, 200)
                self.assertTrue(demo.json()["is_demo"])


if __name__ == "__main__":
    unittest.main()
