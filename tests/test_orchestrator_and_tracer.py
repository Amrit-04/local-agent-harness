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


def test_openai_compat_client_falls_back_without_response_format() -> None:
    import httpx
    from harness.llm import OpenAICompatClient

    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if "response_format" in body:
            return httpx.Response(400, json={"error": "response_format not supported"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"thought":"ok","action":"final_answer","final_answer":"hi"}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as http_client:
        client = OpenAICompatClient(
            base_url="http://localhost:1234/v1",
            model="qwen-test",
            client=http_client,
        )
        r1 = client.chat([{"role": "user", "content": "hi"}], json_mode=True)
        r2 = client.chat([{"role": "user", "content": "again"}], json_mode=True)

    assert len(seen_payloads) == 3  # 1st with json_mode (400), retry without, 2nd call skips json_mode
    assert "response_format" in seen_payloads[0]
    assert "response_format" not in seen_payloads[1]
    assert "response_format" not in seen_payloads[2]
    assert r1.prompt_tokens == 10
    assert r2.completion_tokens == 5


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
