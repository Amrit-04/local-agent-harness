"""Tests for AgentOrchestrator, repair recovery, multi-agent roles, and SQLite TraceStore."""

from __future__ import annotations

import json
from pathlib import Path

from harness.llm import MockLLMClient
from harness.orchestrator import AgentOrchestrator
from harness.schemas import RunConfig
from harness.tracer import TraceStore


def test_orchestrator_repairs_and_logs_repaired_step(tmp_path: Path) -> None:
    db = tmp_path / "traces.db"
    tracer = TraceStore(db)
    (tmp_path / "note.txt").write_text("hello harness", encoding="utf-8")

    # Step 1 attempt 1: wrong arg type -> triggers repair retry -> attempt 2 succeeds.
    # Step 2: fenced JSON final answer -> auto-repaired without extra retry.
    client = MockLLMClient(
        script=[
            json.dumps(
                {
                    "thought": "read note",
                    "action": "call_tool",
                    "tool_name": "read_file",
                    "tool_args": {"path": "note.txt", "max_lines": "10"},
                }
            ),
            json.dumps(
                {
                    "thought": "retry with int max_lines",
                    "action": "call_tool",
                    "tool_name": "read_file",
                    "tool_args": {"path": "note.txt", "max_lines": 10},
                }
            ),
            '```json\n{"thought": "done", "action": "final_answer", "final_answer": "hello harness"}\n```',
        ]
    )
    cfg = RunConfig(
        model=client.model,
        workspace_dir=tmp_path,
        enable_repair=True,
        max_retries=2,
        db_path=db,
    )
    summary = AgentOrchestrator(client, cfg, tracer=tracer).run("Read note.txt", run_id="r-rep")
    assert summary.status == "completed"
    assert summary.final_answer == "hello harness"
    assert summary.total_retries == 1

    steps = tracer.get_steps("r-rep")
    assert len(steps) == 2
    assert steps[0]["status"] == "repaired"
    assert steps[0]["retries"] == 1
    assert steps[0]["tool_name"] == "read_file"
    assert steps[1]["status"] == "repaired"
    assert steps[1]["retries"] == 0

    run_row = tracer.get_run("r-rep")
    assert run_row is not None
    assert run_row["status"] == "completed"
    assert run_row["total_retries"] == 1


def test_orchestrator_no_repair_fails_fast(tmp_path: Path) -> None:
    db = tmp_path / "traces.db"
    tracer = TraceStore(db)
    client = MockLLMClient(
        script=[
            '```json\n{"thought": "done", "action": "final_answer", "final_answer": "ok"}\n```',
        ]
    )
    cfg = RunConfig(
        model=client.model,
        workspace_dir=tmp_path,
        enable_repair=False,
        max_retries=3,
        db_path=db,
    )
    summary = AgentOrchestrator(client, cfg, tracer=tracer).run("Say ok", run_id="r-norep")
    assert summary.status == "failed"
    assert client.calls == 1
    steps = tracer.get_steps("r-norep")
    assert len(steps) == 1
    assert steps[0]["status"] == "failed"
    assert steps[0]["retries"] == 0


def test_orchestrator_feeds_tool_error_as_observation(tmp_path: Path) -> None:
    db = tmp_path / "traces.db"
    tracer = TraceStore(db)
    (tmp_path / "backup.txt").write_text("RECOVERED", encoding="utf-8")

    seen_messages: list[str] = []

    def step2(messages: list[dict[str, str]]) -> str:
        seen_messages.append(messages[-1]["content"])
        return json.dumps(
            {
                "thought": "primary missing, read backup",
                "action": "call_tool",
                "tool_name": "read_file",
                "tool_args": {"path": "backup.txt"},
            }
        )

    client = MockLLMClient(
        script=[
            json.dumps(
                {
                    "thought": "try primary first",
                    "action": "call_tool",
                    "tool_name": "read_file",
                    "tool_args": {"path": "primary.txt"},
                }
            ),
            step2,
            json.dumps(
                {
                    "thought": "report backup",
                    "action": "final_answer",
                    "final_answer": "RECOVERED",
                }
            ),
        ]
    )
    cfg = RunConfig(model=client.model, workspace_dir=tmp_path, db_path=db)
    summary = AgentOrchestrator(client, cfg, tracer=tracer).run("Read file", run_id="r-err")

    assert summary.status == "completed"
    assert summary.final_answer == "RECOVERED"
    assert len(seen_messages) == 1
    assert "TOOL_RESULT:" in seen_messages[0]
    assert '"ok": false' in seen_messages[0].lower()

    steps = tracer.get_steps("r-err")
    assert [s["status"] for s in steps] == ["tool_error", "ok", "ok"]


def test_tracer_migrates_legacy_db_columns(tmp_path: Path) -> None:
    import sqlite3

    db = tmp_path / "legacy.db"
    with sqlite3.connect(str(db)) as conn:
        conn.executescript(
            """
            CREATE TABLE runs (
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
                created_at TEXT NOT NULL,
                finished_at TEXT
            );
            CREATE TABLE steps (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                step INTEGER NOT NULL,
                agent_role TEXT NOT NULL,
                model TEXT NOT NULL,
                retries INTEGER NOT NULL DEFAULT 0,
                tool_name TEXT,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                latency_ms REAL NOT NULL DEFAULT 0.0,
                status TEXT NOT NULL,
                raw_output TEXT NOT NULL DEFAULT '',
                error_detail TEXT,
                created_at TEXT NOT NULL
            );
            INSERT INTO runs (run_id, task, model, status, created_at)
            VALUES ('old-1', 'legacy task', 'old-model', 'completed', '2026-01-01T00:00:00Z');
            """
        )

    store = TraceStore(db)
    row = store.get_run("old-1")
    assert row is not None
    assert row["structured_mode"] == "auto"
    assert store.get_steps("old-1") == []


def test_multi_agent_enforces_readonly_permissions(tmp_path: Path) -> None:
    db = tmp_path / "traces.db"
    tracer = TraceStore(db)
    (tmp_path / "data.txt").write_text("42", encoding="utf-8")

    # Coordinator delegates to 'verifier'; verifier attempts write_file (MUST be blocked),
    # then recovers via retry prompt to read_file, then finishes.
    client = MockLLMClient(
        script=[
            # Coordinator step 1: delegate to verifier
            json.dumps(
                {
                    "thought": "Ask verifier to inspect data.txt.",
                    "action": "call_tool",
                    "tool_name": "delegate_task",
                    "tool_args": {"role": "verifier", "instruction": "Check data.txt"},
                }
            ),
            # Verifier attempt 1: tries forbidden write_file
            json.dumps(
                {
                    "thought": "try to overwrite data.txt",
                    "action": "call_tool",
                    "tool_name": "write_file",
                    "tool_args": {"path": "data.txt", "content": "hacked"},
                }
            ),
            # Verifier retry: uses allowed read_file
            json.dumps(
                {
                    "thought": "read_file is allowed for verifier",
                    "action": "call_tool",
                    "tool_name": "read_file",
                    "tool_args": {"path": "data.txt"},
                }
            ),
            # Verifier final answer
            json.dumps(
                {
                    "thought": "Verified value.",
                    "action": "final_answer",
                    "final_answer": "data.txt contains 42",
                }
            ),
            # Coordinator final answer
            json.dumps(
                {
                    "thought": "Report verified result.",
                    "action": "final_answer",
                    "final_answer": "Verified: 42",
                }
            ),
        ]
    )

    cfg = RunConfig(
        model=client.model,
        workspace_dir=tmp_path,
        multi_agent=True,
        enable_repair=True,
        db_path=db,
    )
    summary = AgentOrchestrator(client, cfg, tracer=tracer).run("Verify data.txt", run_id="r-ma")

    assert summary.status == "completed"
    assert summary.final_answer == "Verified: 42"
    # File MUST remain untouched!
    assert (tmp_path / "data.txt").read_text(encoding="utf-8") == "42"

    steps = tracer.get_steps("r-ma")
    roles = [s["agent_role"] for s in steps]
    assert "coordinator" in roles
    assert "verifier" in roles
    verifier_read_step = next(s for s in steps if s["agent_role"] == "verifier" and s["tool_name"] == "read_file")
    assert verifier_read_step["status"] == "repaired"
    assert verifier_read_step["retries"] == 1
    assert len(tracer.list_runs()) == 1
