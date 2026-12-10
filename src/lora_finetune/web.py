"""Local FastAPI web frontend for testing the Text-to-SQL LoRA adapter."""

from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from lora_finetune.data import format_sql_example
from lora_finetune.modeling import generate_reply, load_inference_model
from lora_finetune.sql_assistant import (
    execute_read_only,
    extract_sql,
    read_sqlite_schema,
    seed_demo_connection,
    validate_read_only_sql,
)

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
SQLITE_MAGIC = b"SQLite format 3\x00"
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_ADAPTER_CANDIDATES = (
    Path("outputs/qwen2.5-0.5b-sql/adapter"),
    Path("qwen-sql-lora-adapter"),
)
DEMO_SAMPLE_QUESTIONS = [
    "What are the names and prices of all Electronics products?",
    "How many products have stock below 15?",
    "Which product has the highest price?",
    "What is the average price per category?",
]


def resolve_default_adapter_dir() -> Path | None:
    """Return the first local directory containing a saved PEFT adapter."""
    for candidate in DEFAULT_ADAPTER_CANDIDATES:
        if (candidate / "adapter_config.json").exists():
            return candidate
    return None


def _json_safe(value: Any) -> Any:
    """Convert SQLite cell values (including BLOB bytes) to JSON-safe values."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"0x{bytes(value).hex()}"
    return value


class SqlModelRunner:
    """Thread-safe wrapper around the base LLM + optional LoRA adapter."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        adapter_dir: Path | None = None,
        dtype: str = "float16",
        generate_fn: Callable[[str, str, bool], str] | None = None,
    ) -> None:
        self.model_id = model_id
        self.adapter_dir = adapter_dir
        self.dtype = dtype
        self._generate_fn = generate_fn
        self._model: Any = None
        self._tokenizer: Any = None
        self._lock = threading.Lock()
        self.device_label = "cpu" if generate_fn is None else "mock"
        self.dtype_label = dtype

    @property
    def is_loaded(self) -> bool:
        return self._generate_fn is not None or self._model is not None

    def ensure_loaded(self) -> None:
        if self.is_loaded:
            return
        with self._lock:
            if self.is_loaded:
                return
            model, tokenizer = load_inference_model(
                model_id=self.model_id,
                adapter_dir=self.adapter_dir,
                dtype=self.dtype,
            )
            self._model = model
            self._tokenizer = tokenizer
            self.device_label = str(getattr(model, "device", "cpu"))
            self.dtype_label = str(getattr(model, "dtype", self.dtype))

    def generate_sql(
        self, schema_sql: str, question: str, use_adapter: bool = True
    ) -> tuple[str, float]:
        self.ensure_loaded()
        start = time.perf_counter()
        with self._lock:
            if self._generate_fn is not None:
                raw = self._generate_fn(schema_sql, question, use_adapter)
            else:
                messages = format_sql_example(context=schema_sql, question=question)["messages"]
                if not use_adapter and self.adapter_dir is not None:
                    with self._model.disable_adapter():
                        raw = generate_reply(self._model, self._tokenizer, messages)
                else:
                    raw = generate_reply(self._model, self._tokenizer, messages)
        return raw, time.perf_counter() - start


class DbManager:
    """Thread-safe read-only SQLite connection and schema inspector."""

    def __init__(self, initial_db_path: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._temp_dir = tempfile.TemporaryDirectory(prefix="lora_sql_ui_")
        self._uploaded_counter = 0
        self.db_path: Path | None = None
        self.db_label = "Demo Store DB"
        if initial_db_path is not None:
            resolved = initial_db_path.resolve()
            if not resolved.exists():
                raise FileNotFoundError(f"Database file not found: {resolved}")
            self.db_path = resolved
            self.db_label = resolved.name

    def close(self) -> None:
        self._temp_dir.cleanup()

    def _connect_path_ro(self, path: Path) -> sqlite3.Connection:
        conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
        conn.execute("PRAGMA query_only = ON;")
        return conn

    def open_connection(self) -> tuple[sqlite3.Connection, str, str, bool]:
        with self._lock:
            db_path = self.db_path
            db_label = self.db_label
        if db_path is None:
            conn, schema_sql = seed_demo_connection()
            return conn, schema_sql, db_label, True
        conn = self._connect_path_ro(db_path)
        schema_sql = read_sqlite_schema(conn)
        return conn, schema_sql, db_label, False

    def use_demo(self) -> None:
        with self._lock:
            self.db_path = None
            self.db_label = "Demo Store DB"

    def set_uploaded_db(self, filename: str, payload: bytes) -> None:
        if not payload:
            raise ValueError("Uploaded file is empty.")
        if len(payload) > MAX_UPLOAD_BYTES:
            raise ValueError("Uploaded database exceeds the 25 MB size limit.")
        if not payload.startswith(SQLITE_MAGIC):
            raise ValueError("File is not a valid SQLite 3 database.")

        safe_name = Path(filename or "uploaded.db").name
        with self._lock:
            self._uploaded_counter += 1
            dest = Path(self._temp_dir.name) / f"upload_{self._uploaded_counter}.db"
            dest.write_bytes(payload)
            conn = self._connect_path_ro(dest)
            try:
                schema_sql = read_sqlite_schema(conn)
            except sqlite3.Error as exc:
                conn.close()
                dest.unlink(missing_ok=True)
                raise ValueError(f"Invalid SQLite database: {exc}") from exc
            conn.close()
            if not schema_sql.strip():
                dest.unlink(missing_ok=True)
                raise ValueError("Uploaded database contains no tables.")
            self.db_path = dest
            self.db_label = safe_name

    def inspect(self) -> dict[str, Any]:
        conn, schema_sql, db_label, is_demo = self.open_connection()
        try:
            table_names = [
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name;"
                ).fetchall()
            ]
            tables: list[dict[str, Any]] = []
            for table_name in table_names:
                quoted = table_name.replace('"', '""')
                cols, rows = execute_read_only(conn, f'SELECT * FROM "{quoted}" LIMIT 5;')
                tables.append(
                    {
                        "name": table_name,
                        "columns": cols,
                        "rows": [[_json_safe(v) for v in row] for row in rows],
                    }
                )
            return {
                "db_label": db_label,
                "is_demo": is_demo,
                "schema_sql": schema_sql,
                "tables": tables,
                "sample_questions": DEMO_SAMPLE_QUESTIONS if is_demo else [],
            }
        finally:
            conn.close()


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    mode: str = Field(default="lora")


def _execute_mode(
    runner: SqlModelRunner,
    db_manager: DbManager,
    schema_sql: str,
    question: str,
    use_adapter: bool,
) -> dict[str, Any]:
    raw_output, elapsed_s = runner.generate_sql(schema_sql, question, use_adapter=use_adapter)
    extracted = extract_sql(raw_output)
    conn, _, _, _ = db_manager.open_connection()
    try:
        safe_sql = validate_read_only_sql(raw_output)
        columns, rows = execute_read_only(conn, safe_sql)
        return {
            "label": "Fine-tuned LoRA" if use_adapter else "Base Model Only",
            "used_adapter": use_adapter,
            "raw_output": raw_output,
            "sql": safe_sql,
            "columns": columns,
            "rows": [[_json_safe(v) for v in row] for row in rows],
            "row_count": len(rows),
            "elapsed_s": round(elapsed_s, 2),
            "error": None,
        }
    except (ValueError, sqlite3.Error) as exc:
        return {
            "label": "Fine-tuned LoRA" if use_adapter else "Base Model Only",
            "used_adapter": use_adapter,
            "raw_output": raw_output,
            "sql": extracted or None,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "elapsed_s": round(elapsed_s, 2),
            "error": str(exc),
        }
    finally:
        conn.close()


def create_app(
    runner: SqlModelRunner | None = None,
    db_manager: DbManager | None = None,
    preload: bool = False,
) -> FastAPI:
    """Create the FastAPI application for interactive Text-to-SQL testing."""
    active_runner = runner or SqlModelRunner(adapter_dir=resolve_default_adapter_dir())
    active_db = db_manager or DbManager()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if preload:
            # Warm the model in the background so the UI binds its port immediately.
            threading.Thread(target=active_runner.ensure_loaded, daemon=True).start()
        try:
            yield
        finally:
            active_db.close()

    app = FastAPI(title="Qwen SQL LoRA Playground", lifespan=lifespan)

    def _info_payload() -> dict[str, Any]:
        db_info = active_db.inspect()
        return {
            "model_id": active_runner.model_id,
            "adapter_dir": str(active_runner.adapter_dir) if active_runner.adapter_dir else None,
            "has_adapter": active_runner.adapter_dir is not None,
            "loaded": active_runner.is_loaded,
            "device": active_runner.device_label,
            "dtype": active_runner.dtype_label,
            **db_info,
        }

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return HTML_PAGE

    @app.get("/api/info")
    async def get_info() -> dict[str, Any]:
        return _info_payload()

    @app.post("/api/db/demo")
    async def switch_demo_db() -> dict[str, Any]:
        active_db.use_demo()
        return _info_payload()

    @app.post("/api/db/upload")
    async def upload_db(request: Request) -> dict[str, Any]:
        payload = await request.body()
        filename = request.headers.get("x-filename", "uploaded.db")
        try:
            active_db.set_uploaded_db(filename, payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _info_payload()

    @app.post("/api/query")
    def run_query(req: QueryRequest) -> dict[str, Any]:
        question = req.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="Question cannot be empty.")
        if req.mode not in {"lora", "base", "compare"}:
            raise HTTPException(status_code=400, detail="Mode must be 'lora', 'base', or 'compare'.")
        if req.mode in {"lora", "compare"} and active_runner.adapter_dir is None:
            raise HTTPException(status_code=400, detail="No LoRA adapter directory is configured.")

        conn, schema_sql, db_label, _ = active_db.open_connection()
        conn.close()
        if not schema_sql.strip():
            raise HTTPException(status_code=400, detail="Active database has no tables.")

        modes = [True, False] if req.mode == "compare" else [req.mode == "lora"]
        results = [
            _execute_mode(active_runner, active_db, schema_sql, question, use_adapter)
            for use_adapter in modes
        ]
        return {"question": question, "db_label": db_label, "results": results}

    return app


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>SQL Assistant</title>
<style>
  :root {
    --bg: #f8fafc;
    --card: #ffffff;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #64748b;
    --accent: #0f172a;
    --ok: #16a34a;
    --warn: #d97706;
    --err: #dc2626;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }
  .wrap {
    max-width: 680px;
    margin: 48px auto;
    padding: 0 20px;
  }
  .top {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 20px;
  }
  h1 {
    margin: 0;
    font-size: 1.4rem;
    font-weight: 600;
    letter-spacing: -0.02em;
  }
  .status {
    font-size: 0.85rem;
    color: var(--muted);
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--warn);
  }
  .dot.ready { background: var(--ok); }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
  }
  textarea {
    width: 100%;
    min-height: 76px;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
    font: inherit;
    font-size: 0.98rem;
    color: var(--text);
    background: #fff;
    resize: vertical;
  }
  textarea:focus { outline: 2px solid #cbd5e1; border-color: #94a3b8; }
  .actions {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-top: 12px;
  }
  .hint { font-size: 0.82rem; color: var(--muted); }
  button.primary {
    background: var(--accent);
    color: #fff;
    border: none;
    border-radius: 9px;
    padding: 9px 20px;
    font: inherit;
    font-size: 0.92rem;
    font-weight: 500;
    cursor: pointer;
  }
  button.primary:hover { opacity: 0.9; }
  button.primary:disabled { opacity: 0.5; cursor: wait; }
  .examples {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 14px;
  }
  .example {
    background: #f1f5f9;
    border: none;
    border-radius: 999px;
    padding: 5px 12px;
    font: inherit;
    font-size: 0.8rem;
    color: #334155;
    cursor: pointer;
  }
  .example:hover { background: #e2e8f0; }
  .result {
    margin-top: 18px;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.92rem;
  }
  th, td {
    text-align: left;
    padding: 9px 10px;
    border-bottom: 1px solid var(--border);
  }
  th {
    color: var(--muted);
    font-weight: 500;
    font-size: 0.82rem;
  }
  tr:last-child td { border-bottom: none; }
  .error {
    color: var(--err);
    font-size: 0.92rem;
  }
  details {
    margin-top: 14px;
    font-size: 0.85rem;
    color: var(--muted);
  }
  summary { cursor: pointer; user-select: none; }
  pre {
    margin: 8px 0 0;
    padding: 10px 12px;
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 8px;
    color: var(--text);
    font-size: 0.82rem;
    overflow-x: auto;
    white-space: pre-wrap;
  }
  .db-footer {
    margin-top: 18px;
    padding: 0 4px;
  }
  .db-actions {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin: 10px 0;
  }
  .link-btn {
    background: #fff;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 11px;
    font: inherit;
    font-size: 0.82rem;
    color: var(--text);
    cursor: pointer;
  }
  .link-btn:hover { background: #f1f5f9; }
  .link-btn input { display: none; }
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <h1>SQL Assistant</h1>
    <div class="status">
      <span class="dot" id="statusDot"></span>
      <span id="statusText">Loading model...</span>
    </div>
  </div>

  <div class="card">
    <textarea id="questionInput" placeholder="Ask a question about your data..."></textarea>
    <div class="examples" id="sampleChips"></div>
    <div class="actions">
      <span class="hint" id="dbNameHint">Database: Demo Store DB</span>
      <button type="button" class="primary" id="askBtn">Ask</button>
    </div>
  </div>

  <div id="resultArea"></div>

  <details class="db-footer">
    <summary id="dbSummary">View database tables or switch file</summary>
    <div class="db-actions">
      <button type="button" class="link-btn" id="demoBtn">Reset to Demo DB</button>
      <label class="link-btn">
        Open .db file
        <input type="file" id="dbFileInput" accept=".db,.sqlite,.sqlite3" />
      </label>
    </div>
    <div id="tablePreviews"></div>
  </details>
</div>

<script>
const esc = (s) => String(s ?? "")
  .replace(/&/g, "&amp;").replace(/</g, "&lt;")
  .replace(/>/g, "&gt;").replace(/"/g, "&quot;");

function renderTable(columns, rows) {
  if (!columns || !columns.length) return '<div class="hint">No columns returned.</div>';
  const head = columns.map((c) => `<th>${esc(c)}</th>`).join("");
  const body = rows.length
    ? rows.map((r) => `<tr>${r.map((v) => `<td>${esc(v)}</td>`).join("")}</tr>`).join("")
    : `<tr><td colspan="${columns.length}" class="hint">No matching rows</td></tr>`;
  return `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}

function renderInfo(info) {
  const dot = document.getElementById("statusDot");
  const statusText = document.getElementById("statusText");
  if (info.loaded) {
    dot.classList.add("ready");
    statusText.textContent = "Ready";
  } else {
    dot.classList.remove("ready");
    statusText.textContent = "Loading model...";
    setTimeout(refreshInfo, 2000);
  }

  document.getElementById("dbNameHint").textContent = `Database: ${info.db_label}`;

  const chips = document.getElementById("sampleChips");
  chips.innerHTML = (info.sample_questions || []).slice(0, 3).map((q) =>
    `<button type="button" class="example">${esc(q)}</button>`
  ).join("");
  chips.querySelectorAll(".example").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("questionInput").value = btn.textContent;
      document.getElementById("questionInput").focus();
    });
  });

  document.getElementById("tablePreviews").innerHTML = (info.tables || []).map((t) =>
    `<div style="margin-top:10px"><strong>${esc(t.name)}</strong>${renderTable(t.columns, t.rows)}</div>`
  ).join("");
}

async function refreshInfo() {
  const res = await fetch("/api/info");
  renderInfo(await res.json());
}

async function runQuery() {
  const input = document.getElementById("questionInput");
  const question = input.value.trim();
  if (!question) return;

  const btn = document.getElementById("askBtn");
  const area = document.getElementById("resultArea");
  btn.disabled = true;
  btn.textContent = "Thinking...";

  try {
    const res = await fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, mode: "lora" }),
    });
    const data = await res.json();
    if (!res.ok) {
      area.innerHTML = `<div class="result"><div class="error">${esc(data.detail || "Request failed")}</div></div>`;
      return;
    }
    const r = data.results[0];
    area.innerHTML = `
      <div class="result">
        ${r.error
          ? `<div class="error">${esc(r.error)}</div>`
          : renderTable(r.columns, r.rows)}
        <details>
          <summary>Generated SQL (${r.elapsed_s}s)</summary>
          <pre>${esc(r.sql || r.raw_output || "")}</pre>
        </details>
      </div>
    `;
    await refreshInfo();
  } catch (err) {
    area.innerHTML = `<div class="result"><div class="error">${esc(err.message)}</div></div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "Ask";
  }
}

document.getElementById("askBtn").addEventListener("click", runQuery);
document.getElementById("questionInput").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    runQuery();
  }
});
document.getElementById("demoBtn").addEventListener("click", async () => {
  const res = await fetch("/api/db/demo", { method: "POST" });
  renderInfo(await res.json());
  document.getElementById("resultArea").innerHTML = "";
});
document.getElementById("dbFileInput").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const res = await fetch("/api/db/upload", {
    method: "POST",
    headers: { "x-filename": file.name },
    body: await file.arrayBuffer(),
  });
  const data = await res.json();
  if (!res.ok) {
    document.getElementById("resultArea").innerHTML =
      `<div class="result"><div class="error">${esc(data.detail || "Upload failed")}</div></div>`;
    return;
  }
  renderInfo(data);
  document.getElementById("resultArea").innerHTML = "";
});

refreshInfo();
</script>
</body>
</html>
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch the local Text-to-SQL LoRA web tester.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--db", type=Path, default=None, help="Optional SQLite DB file to load.")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--lazy",
        action="store_true",
        help="Defer loading the model until the first query instead of at startup.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    args = build_parser().parse_args(argv)
    adapter_dir = args.adapter_dir if args.adapter_dir is not None else resolve_default_adapter_dir()
    if args.adapter_dir is not None and not args.adapter_dir.exists():
        raise FileNotFoundError(f"Adapter directory not found: {args.adapter_dir}")

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    runner = SqlModelRunner(model_id=args.model_id, adapter_dir=adapter_dir, dtype=args.dtype)
    db_manager = DbManager(initial_db_path=args.db)
    app = create_app(runner=runner, db_manager=db_manager, preload=not args.lazy)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
