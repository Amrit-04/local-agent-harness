"""Tests for the 12-task deterministic benchmark matrix in mock mode."""

from __future__ import annotations

from pathlib import Path

from benchmarks.run_bench import (
    format_markdown_table,
    load_tasks,
    run_comparison_benchmark,
)


def test_benchmark_tasks_yaml_has_12_tasks() -> None:
    tasks = load_tasks()
    assert len(tasks) == 12
    ids = {t["id"] for t in tasks}
    assert len(ids) == 12
    for task in tasks:
        assert "prompt" in task
        assert "verifier" in task


def test_mock_benchmark_three_mode_matrix(tmp_path: Path) -> None:
    db_path = tmp_path / "bench_traces.db"
    report, report_path = run_comparison_benchmark(
        modes="off,repair,schema_repair",
        db_path=db_path,
        report_dir=tmp_path,
        mock=True,
    )
    assert report_path.exists()
    assert report["is_mock"] is True
    assert report["source"] == "mock_regression"

    by_mode = {m["mode"]: m for m in report["modes"]}
    assert list(by_mode.keys()) == ["off", "repair", "schema_repair"]

    # off fails all 9 faulted tasks (3 clean pass); repair and schema_repair pass 12/12.
    assert by_mode["off"]["tasks_passed"] == 3
    assert by_mode["repair"]["tasks_passed"] == 12
    assert by_mode["schema_repair"]["tasks_passed"] == 12

    # schema_repair prevents syntax/wrapper faults up front, so fewer repaired steps than repair.
    assert by_mode["schema_repair"]["repaired_steps"] < by_mode["repair"]["repaired_steps"]
    assert by_mode["schema_repair"]["total_retries"] <= by_mode["repair"]["total_retries"]

    rescued = [d for d in report["task_diffs"] if d["rescued"]]
    assert len(rescued) == 9

    md = format_markdown_table(report)
    assert "`off`" in md
    assert "`repair`" in md
    assert "`schema_repair`" in md


def test_benchmark_max_tasks_limits_run(tmp_path: Path) -> None:
    report, _ = run_comparison_benchmark(
        modes="off,schema_repair",
        max_tasks=3,
        db_path=tmp_path / "t.db",
        report_dir=tmp_path,
        mock=True,
    )
    assert len(report["modes"]) == 2
    assert all(m["tasks_total"] == 3 for m in report["modes"])
    assert len(report["task_diffs"]) == 3
