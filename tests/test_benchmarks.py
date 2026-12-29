"""Tests for the 12-task deterministic benchmark suite in mock mode."""

from __future__ import annotations

from pathlib import Path

from benchmarks.run_bench import load_tasks, run_comparison_benchmark


def test_benchmark_tasks_yaml_has_12_tasks() -> None:
    tasks = load_tasks()
    assert len(tasks) == 12
    ids = {t["id"] for t in tasks}
    assert len(ids) == 12
    for task in tasks:
        assert "prompt" in task
        assert "verifier" in task


def test_mock_benchmark_shows_repair_improvement(tmp_path: Path) -> None:
    db_path = tmp_path / "bench_traces.db"
    report, report_path = run_comparison_benchmark(
        db_path=db_path,
        report_dir=tmp_path,
        mock=True,
    )
    assert report_path.exists()
    assert report["source"] == "mock_regression"

    wr = report["with_repair"]
    nr = report["without_repair"]

    assert wr["tasks_total"] == 12
    assert nr["tasks_total"] == 12
    # All 12 tasks pass with repair enabled; only the 3 clean control tasks pass without repair.
    assert wr["tasks_passed"] == 12
    assert nr["tasks_passed"] < wr["tasks_passed"]
    assert nr["tasks_passed"] == 3
    assert wr["repaired_steps"] > 0
    assert wr["repair_recovery_rate"] == 1.0
