"""Benchmark runner comparing with-repair vs. without-repair on deterministic tasks."""

from __future__ import annotations

import json
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from harness.llm import LLMClient, MockLLMClient, OpenAICompatClient
from harness.orchestrator import AgentOrchestrator
from harness.sandbox import SandboxExecutor, make_sandbox
from harness.schemas import RunConfig, RunSummary
from harness.tracer import TraceStore, get_default_db_path

DEFAULT_TASKS_PATH = Path(__file__).resolve().parent / "tasks.yaml"
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def load_tasks(tasks_path: Path | None = None) -> list[dict[str, Any]]:
    """Load benchmark task definitions from YAML."""
    path = tasks_path or DEFAULT_TASKS_PATH
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("tasks"), list):
        raise ValueError(f"Invalid benchmark tasks file: {path}")
    return data["tasks"]


def verify_task(
    verifier: dict[str, Any],
    summary: RunSummary,
    workspace_dir: Path,
    sandbox: SandboxExecutor,
) -> tuple[bool, str]:
    """Programmatically verify a benchmark task result (no LLM-as-judge)."""
    if summary.status != "completed":
        return False, f"run status was '{summary.status}'"

    vtype = verifier.get("type")
    answer = summary.final_answer or ""

    if vtype == "exact_contains":
        expected = str(verifier["expected"])
        ok = expected in answer
        return ok, f"expected substring {expected!r}" if not ok else "ok"

    if vtype == "number_approx":
        expected = float(verifier["expected"])
        tolerance = float(verifier.get("tolerance", 1e-3))
        nums = [float(m) for m in _NUMBER_RE.findall(answer)]
        ok = any(abs(val - expected) <= tolerance for val in nums)
        return (
            ok,
            f"expected ~{expected} (±{tolerance}), got {answer!r}" if not ok else "ok",
        )

    if vtype == "file_contains":
        target = workspace_dir / str(verifier["path"])
        if not target.exists():
            return False, f"missing file {verifier['path']!r}"
        content = target.read_text(encoding="utf-8")
        expected = str(verifier["expected"])
        ok = expected in content
        return ok, f"file missing substring {expected!r}" if not ok else "ok"

    if vtype == "file_json_equals":
        target = workspace_dir / str(verifier["path"])
        if not target.exists():
            return False, f"missing file {verifier['path']!r}"
        try:
            actual = json.loads(target.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            return False, f"invalid JSON in {verifier['path']!r}: {exc}"
        expected = verifier["expected"]
        ok = actual == expected
        return ok, f"expected {expected!r}, got {actual!r}" if not ok else "ok"

    if vtype == "python_assert":
        code = str(verifier["code"])
        res = sandbox.execute(code, workspace_dir, timeout_s=10.0, max_output_chars=2000)
        return res.ok, "ok" if res.ok else (res.error or f"exit code {res.exit_code}")

    return False, f"unknown verifier type: {vtype!r}"


def _prepare_workspace(files: dict[str, str], workspace_dir: Path) -> None:
    for rel_path, content in (files or {}).items():
        target = workspace_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def run_suite(
    *,
    enable_repair: bool,
    tasks: list[dict[str, Any]],
    tracer: TraceStore,
    sandbox_mode: str = "subprocess",
    mock: bool = True,
    base_url: str = "http://localhost:1234/v1",
    model: str = "local-model",
    api_key: str = "not-needed",
    max_steps: int = 8,
    max_retries: int = 3,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Run all benchmark tasks in one mode (repair on or off) and return structured results."""
    mode_label = "with_repair" if enable_repair else "without_repair"
    sandbox = make_sandbox(sandbox_mode)
    results: list[dict[str, Any]] = []
    run_ids: list[str] = []

    for task in tasks:
        task_id = str(task["id"])
        fault = str(task.get("mock_fault", "none"))
        raw_prompt = str(task["prompt"])
        # Embed a deterministic tag only in mock mode so real LLMs see pure task prompts.
        prompt = f"[BENCH:{task_id}:fault={fault}] {raw_prompt}" if mock else raw_prompt

        with tempfile.TemporaryDirectory(prefix=f"lah-bench-{task_id}-") as tmpdir:
            ws = Path(tmpdir)
            _prepare_workspace(task.get("files") or {}, ws)

            client: LLMClient
            if mock:
                client = MockLLMClient(model="mock-local-llm", inject_faults=True)
            else:
                client = OpenAICompatClient(
                    base_url=base_url,
                    model=model,
                    api_key=api_key,
                    temperature=0.0,
                    timeout_s=max(timeout_s, 60.0),
                )

            cfg = RunConfig(
                base_url=base_url,
                model=client.model,
                api_key=api_key,
                max_steps=max_steps,
                max_retries=max_retries,
                sandbox_mode="docker" if sandbox_mode == "docker" else "subprocess",
                workspace_dir=ws,
                timeout_s=timeout_s,
                enable_repair=enable_repair,
                db_path=tracer.db_path,
            )
            orch = AgentOrchestrator(client, cfg, tracer=tracer, sandbox=sandbox)
            mode_tag = "on" if enable_repair else "off"
            rid = f"bench-{mode_tag}-{task_id[:10]}-{uuid.uuid4().hex[:6]}"
            try:
                summary = orch.run(prompt, run_id=rid)
            finally:
                if isinstance(client, OpenAICompatClient):
                    client.close()

            passed, reason = verify_task(task["verifier"], summary, ws, sandbox)
            run_ids.append(rid)
            results.append(
                {
                    "task_id": task_id,
                    "category": task.get("category", ""),
                    "mock_fault": fault if mock else None,
                    "run_id": rid,
                    "status": summary.status,
                    "passed": passed,
                    "reason": reason,
                    "steps": summary.steps,
                    "retries": summary.total_retries,
                    "tokens": summary.total_tokens,
                    "latency_ms": round(summary.total_latency_ms, 2),
                }
            )

    agg = tracer.get_aggregate_stats(run_ids)
    passed_count = sum(1 for r in results if r["passed"])
    total = len(results)
    return {
        "mode": mode_label,
        "enable_repair": enable_repair,
        "mock": mock,
        "model": "mock-local-llm" if mock else model,
        "tasks_total": total,
        "tasks_passed": passed_count,
        "pass_rate": (passed_count / total) if total else 0.0,
        "repaired_steps": agg["repaired_steps"],
        "failed_steps": agg["failed_steps"],
        "repair_recovery_rate": agg["repair_recovery_rate"],
        "total_retries": agg["total_retries"],
        "avg_retries_per_task": agg["avg_retries_per_run"],
        "total_tokens": agg["total_tokens"],
        "avg_latency_ms": agg["avg_latency_ms"],
        "total_latency_ms": agg["total_latency_ms"],
        "results": results,
    }


def run_comparison_benchmark(
    *,
    tasks_path: Path | None = None,
    db_path: Path | None = None,
    report_dir: Path | None = None,
    sandbox_mode: str = "subprocess",
    mock: bool = True,
    base_url: str = "http://localhost:1234/v1",
    model: str = "local-model",
    api_key: str = "not-needed",
    max_steps: int = 8,
    max_retries: int = 3,
    timeout_s: float = 15.0,
) -> tuple[dict[str, Any], Path]:
    """Run both with-repair and without-repair suites and save a JSON report."""
    tasks = load_tasks(tasks_path)
    resolved_db = db_path or get_default_db_path()
    tracer = TraceStore(resolved_db)

    with_repair = run_suite(
        enable_repair=True,
        tasks=tasks,
        tracer=tracer,
        sandbox_mode=sandbox_mode,
        mock=mock,
        base_url=base_url,
        model=model,
        api_key=api_key,
        max_steps=max_steps,
        max_retries=max_retries,
        timeout_s=timeout_s,
    )
    without_repair = run_suite(
        enable_repair=False,
        tasks=tasks,
        tracer=tracer,
        sandbox_mode=sandbox_mode,
        mock=mock,
        base_url=base_url,
        model=model,
        api_key=api_key,
        max_steps=max_steps,
        max_retries=max_retries,
        timeout_s=timeout_s,
    )

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = {
        "timestamp": ts,
        "source": "mock_regression" if mock else "real_local_llm",
        "sandbox_mode": sandbox_mode,
        "model": "mock-local-llm" if mock else model,
        "with_repair": with_repair,
        "without_repair": without_repair,
    }

    out_dir = report_dir or resolved_db.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"bench_{'mock' if mock else 'real'}_{ts}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report, report_path


if __name__ == "__main__":
    data, path = run_comparison_benchmark(mock=True)
    print(f"Saved report to {path}")
    print(
        f"with_repair: {data['with_repair']['tasks_passed']}/{data['with_repair']['tasks_total']} | "
        f"without_repair: {data['without_repair']['tasks_passed']}/{data['without_repair']['tasks_total']}"
    )
