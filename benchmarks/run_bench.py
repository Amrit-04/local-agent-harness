"""Benchmark runner comparing scaffold modes (off, repair, schema_repair) on deterministic tasks."""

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
from harness.schemas import RunConfig, RunSummary, StructuredMode
from harness.tracer import TraceStore, get_default_db_path

DEFAULT_TASKS_PATH = Path(__file__).resolve().parent / "tasks.yaml"
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")

BENCH_MODE_SPECS: dict[str, tuple[StructuredMode, bool]] = {
    "off": ("off", False),
    "repair": ("json", True),
    "schema_repair": ("auto", True),
}
DEFAULT_BENCH_MODES = ("off", "repair", "schema_repair")


def parse_modes(modes_str: str | list[str] | tuple[str, ...] | None) -> list[str]:
    """Parse and validate requested benchmark mode names."""
    if modes_str is None:
        return list(DEFAULT_BENCH_MODES)
    raw_items = modes_str.split(",") if isinstance(modes_str, str) else list(modes_str)
    parsed = [m.strip() for m in raw_items if m.strip()]
    if not parsed:
        raise ValueError("At least one benchmark mode must be specified.")
    invalid = [m for m in parsed if m not in BENCH_MODE_SPECS]
    if invalid:
        allowed = ", ".join(BENCH_MODE_SPECS)
        raise ValueError(f"Unknown benchmark mode(s): {', '.join(invalid)}. Allowed: {allowed}.")
    # Preserve order while deduplicating.
    return list(dict.fromkeys(parsed))


def load_tasks(
    tasks_path: Path | None = None, *, max_tasks: int | None = None
) -> list[dict[str, Any]]:
    """Load benchmark task definitions from YAML."""
    path = tasks_path or DEFAULT_TASKS_PATH
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("tasks"), list):
        raise ValueError(f"Invalid benchmark tasks file: {path}")
    tasks = data["tasks"]
    if max_tasks is not None:
        if max_tasks < 1:
            raise ValueError("max_tasks must be >= 1.")
        tasks = tasks[:max_tasks]
    return tasks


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
        return ok, f"expected ~{expected} (±{tolerance}), got {answer!r}" if not ok else "ok"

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
    mode: str,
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
    """Run all tasks under a single benchmark mode and return structured metrics."""
    structured_mode, enable_repair = BENCH_MODE_SPECS[mode]
    sandbox = make_sandbox(sandbox_mode)
    results: list[dict[str, Any]] = []
    run_ids: list[str] = []

    for task in tasks:
        task_id = str(task["id"])
        fault = str(task.get("mock_fault", "none"))
        raw_prompt = str(task["prompt"])
        # Embed deterministic task/fault tag only in mock mode so real LLMs see pure prompts.
        prompt = f"[BENCH:{task_id}:fault={fault}] {raw_prompt}" if mock else raw_prompt

        with tempfile.TemporaryDirectory(prefix=f"lah-bench-{mode}-{task_id}-") as tmpdir:
            ws = Path(tmpdir)
            _prepare_workspace(task.get("files") or {}, ws)

            client: LLMClient
            if mock:
                client = MockLLMClient(
                    model="mock-local-llm",
                    inject_faults=True,
                    structured_mode=structured_mode,
                )
            else:
                client = OpenAICompatClient(
                    base_url=base_url,
                    model=model,
                    api_key=api_key,
                    temperature=0.0,
                    timeout_s=max(timeout_s, 60.0),
                    structured_mode=structured_mode,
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
                structured_mode=structured_mode,
                db_path=tracer.db_path,
            )
            orch = AgentOrchestrator(client, cfg, tracer=tracer, sandbox=sandbox)
            rid = f"bench-{mode}-{task_id[:10]}-{uuid.uuid4().hex[:6]}"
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
        "mode": mode,
        "structured_mode": structured_mode,
        "enable_repair": enable_repair,
        "is_mock": mock,
        "model": "mock-local-llm" if mock else model,
        "tasks_total": total,
        "tasks_passed": passed_count,
        "pass_rate": (passed_count / total) if total else 0.0,
        "repaired_steps": agg["repaired_steps"],
        "failed_steps": agg["failed_steps"],
        "repair_recovery_rate": agg["repair_recovery_rate"],
        "total_retries": agg["total_retries"],
        "avg_retries": agg["avg_retries_per_run"],
        "total_tokens": agg["total_tokens"],
        "avg_latency_ms": agg["avg_latency_ms"],
        "total_latency_ms": agg["total_latency_ms"],
        "results": results,
    }


def _build_task_diffs(
    tasks: list[dict[str, Any]], mode_summaries: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    by_mode = {
        m["mode"]: {r["task_id"]: r for r in m["results"]} for m in mode_summaries
    }
    diffs: list[dict[str, Any]] = []
    for task in tasks:
        tid = str(task["id"])
        outcomes = {mode: bool(rows[tid]["passed"]) for mode, rows in by_mode.items()}
        diffs.append(
            {
                "task_id": tid,
                "category": task.get("category", ""),
                "outcomes": outcomes,
                "rescued": len(set(outcomes.values())) > 1,
            }
        )
    return diffs


def format_markdown_table(report: dict[str, Any]) -> str:
    """Render a copy-pasteable Markdown summary table for the benchmark report."""
    lines = [
        "| Mode | Structured | Repair | Pass Rate | Passed/Total | Repaired Steps | Avg Retries | Avg Latency (ms) | Total Tokens |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in report["modes"]:
        lines.append(
            f"| `{m['mode']}` | `{m['structured_mode']}` | "
            f"{'on' if m['enable_repair'] else 'off'} | "
            f"{m['pass_rate'] * 100:.1f}% | "
            f"{m['tasks_passed']}/{m['tasks_total']} | "
            f"{m['repaired_steps']} | "
            f"{m['avg_retries']:.2f} | "
            f"{m['avg_latency_ms']:.1f} | "
            f"{m['total_tokens']} |"
        )
    return "\n".join(lines)


def run_comparison_benchmark(
    *,
    modes: str | list[str] | tuple[str, ...] | None = None,
    max_tasks: int | None = None,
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
    """Run the multi-mode benchmark matrix and save a JSON report."""
    selected_modes = parse_modes(modes)
    tasks = load_tasks(tasks_path, max_tasks=max_tasks)
    resolved_db = db_path or get_default_db_path()
    tracer = TraceStore(resolved_db)

    mode_summaries = [
        run_suite(
            mode=mode,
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
        for mode in selected_modes
    ]

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = {
        "timestamp": ts,
        "is_mock": mock,
        "source": "mock_regression" if mock else "real_local_llm",
        "sandbox_mode": sandbox_mode,
        "model": "mock-local-llm" if mock else model,
        "modes": mode_summaries,
        "task_diffs": _build_task_diffs(tasks, mode_summaries),
    }

    out_dir = report_dir or resolved_db.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"bench_{ts}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report, report_path


if __name__ == "__main__":
    data, path = run_comparison_benchmark(mock=True)
    print(f"Saved report to {path}")
    print(format_markdown_table(data))
