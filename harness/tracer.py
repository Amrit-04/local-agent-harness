"""SQLite telemetry store for runs and per-step traces."""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from harness.schemas import RunSummary, StepTrace

DEFAULT_DB_PATH = Path(".harness_traces") / "traces.db"


def get_default_db_path() -> Path:
    """Resolve the trace database path from env var or default relative path."""
    env_path = os.environ.get("HARNESS_TRACES_DB")
    if env_path:
        return Path(env_path)
    return DEFAULT_DB_PATH


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _ensure_columns(
    conn: sqlite3.Connection, table: str, column_defs: dict[str, str]
) -> None:
    """Add any missing columns to an existing SQLite table without losing data."""
    existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    for col_name, col_ddl in column_defs.items():
        if col_name not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_ddl}")


class TraceStore:
    """Lightweight stdlib sqlite3 store for run summaries and step-level traces."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        *,
        read_only: bool = False,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else get_default_db_path()
        self.read_only = read_only
        if not self.read_only:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self.read_only:
            uri = f"file:{self.db_path.resolve().as_posix()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True)
        else:
            conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    task TEXT NOT NULL,
                    model TEXT NOT NULL,
                    status TEXT NOT NULL,
                    final_answer TEXT,
                    steps INTEGER NOT NULL DEFAULT 0,
                    total_retries INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    total_latency_ms REAL NOT NULL DEFAULT 0.0,
                    sandbox_mode TEXT NOT NULL DEFAULT 'subprocess',
                    multi_agent INTEGER NOT NULL DEFAULT 0,
                    enable_repair INTEGER NOT NULL DEFAULT 1,
                    structured_mode TEXT NOT NULL DEFAULT 'auto',
                    created_at TEXT NOT NULL,
                    finished_at TEXT
                );

                CREATE TABLE IF NOT EXISTS steps (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    agent_role TEXT NOT NULL,
                    model TEXT NOT NULL,
                    retries INTEGER NOT NULL DEFAULT 0,
                    response_mode TEXT NOT NULL DEFAULT 'unknown',
                    tool_name TEXT,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    status TEXT NOT NULL,
                    raw_output TEXT NOT NULL DEFAULT '',
                    error_detail TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES runs(run_id)
                );

                CREATE INDEX IF NOT EXISTS idx_steps_run_id ON steps(run_id);
                """
            )
            # Safe migrations for trace DBs created before structured_mode / response_mode.
            _ensure_columns(
                conn, "runs", {"structured_mode": "TEXT NOT NULL DEFAULT 'auto'"}
            )
            _ensure_columns(
                conn, "steps", {"response_mode": "TEXT NOT NULL DEFAULT 'unknown'"}
            )

    def start_run(
        self,
        run_id: str,
        task: str,
        model: str,
        *,
        sandbox_mode: str = "subprocess",
        multi_agent: bool = False,
        enable_repair: bool = True,
        structured_mode: str = "auto",
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, task, model, status, sandbox_mode,
                    multi_agent, enable_repair, structured_mode, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    task,
                    model,
                    "running",
                    sandbox_mode,
                    int(multi_agent),
                    int(enable_repair),
                    structured_mode,
                    _utc_now_iso(),
                ),
            )

    def log_step(self, trace: StepTrace) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO steps (
                    run_id, step, agent_role, model, retries, response_mode,
                    tool_name, prompt_tokens, completion_tokens, latency_ms,
                    status, raw_output, error_detail, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace.run_id,
                    trace.step,
                    trace.agent_role,
                    trace.model,
                    trace.retries,
                    trace.response_mode,
                    trace.tool_name,
                    trace.prompt_tokens,
                    trace.completion_tokens,
                    trace.latency_ms,
                    trace.status,
                    trace.raw_output,
                    trace.error_detail,
                    _utc_now_iso(),
                ),
            )

    def finish_run(self, summary: RunSummary) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE runs
                SET status = ?,
                    final_answer = ?,
                    steps = ?,
                    total_retries = ?,
                    total_tokens = ?,
                    total_latency_ms = ?,
                    finished_at = ?
                WHERE run_id = ?
                """,
                (
                    summary.status,
                    summary.final_answer,
                    summary.steps,
                    summary.total_retries,
                    summary.total_tokens,
                    summary.total_latency_ms,
                    _utc_now_iso(),
                    summary.run_id,
                ),
            )

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        if self.read_only and not self.db_path.exists():
            return None
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            return dict(row) if row is not None else None

    def get_steps(self, run_id: str) -> list[dict[str, Any]]:
        if self.read_only and not self.db_path.exists():
            return []
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM steps WHERE run_id = ? ORDER BY step ASC, id ASC",
                (run_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        if self.read_only and not self.db_path.exists():
            return []
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_aggregate_stats(self, run_ids: list[str]) -> dict[str, Any]:
        """Compute aggregate telemetry across a list of run IDs."""
        if not run_ids or (self.read_only and not self.db_path.exists()):
            return {
                "runs": 0,
                "completed_runs": 0,
                "total_steps": 0,
                "repaired_steps": 0,
                "failed_steps": 0,
                "tool_error_steps": 0,
                "total_retries": 0,
                "avg_retries_per_run": 0.0,
                "total_tokens": 0,
                "total_latency_ms": 0.0,
                "avg_latency_ms": 0.0,
                "repair_recovery_rate": 0.0,
            }

        placeholders = ",".join("?" for _ in run_ids)
        with self._connect() as conn:
            run_row = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS runs,
                    SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) AS completed_runs,
                    SUM(steps) AS total_steps,
                    SUM(total_retries) AS total_retries,
                    SUM(total_tokens) AS total_tokens,
                    SUM(total_latency_ms) AS total_latency_ms
                FROM runs
                WHERE run_id IN ({placeholders})
                """,
                run_ids,
            ).fetchone()

            step_row = conn.execute(
                f"""
                SELECT
                    SUM(CASE WHEN status = 'repaired' THEN 1 ELSE 0 END) AS repaired_steps,
                    SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed_steps,
                    SUM(CASE WHEN status = 'tool_error' THEN 1 ELSE 0 END) AS tool_error_steps
                FROM steps
                WHERE run_id IN ({placeholders})
                """,
                run_ids,
            ).fetchone()

        runs_count = int(run_row["runs"] or 0)
        repaired_steps = int(step_row["repaired_steps"] or 0)
        failed_steps = int(step_row["failed_steps"] or 0)
        repair_attempts = repaired_steps + failed_steps
        total_latency = float(run_row["total_latency_ms"] or 0.0)
        total_retries = int(run_row["total_retries"] or 0)

        return {
            "runs": runs_count,
            "completed_runs": int(run_row["completed_runs"] or 0),
            "total_steps": int(run_row["total_steps"] or 0),
            "repaired_steps": repaired_steps,
            "failed_steps": failed_steps,
            "tool_error_steps": int(step_row["tool_error_steps"] or 0),
            "total_retries": total_retries,
            "avg_retries_per_run": (total_retries / runs_count) if runs_count else 0.0,
            "total_tokens": int(run_row["total_tokens"] or 0),
            "total_latency_ms": total_latency,
            "avg_latency_ms": (total_latency / runs_count) if runs_count else 0.0,
            "repair_recovery_rate": (
                (repaired_steps / repair_attempts) if repair_attempts else 0.0
            ),
        }
