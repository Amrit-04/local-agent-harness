"""Tests for the minimal read-only FastAPI trace viewer."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from harness.schemas import RunSummary, StepTrace
from harness.tracer import TraceStore
from harness.viewer import create_app


def _seed_db(db_path: Path) -> None:
    store = TraceStore(db_path)
    store.start_run(
        "run-xss",
        "Check <script>alert(1)</script> safety",
        "mock-local-llm",
        enable_repair=True,
        structured_mode="auto",
    )
    store.log_step(
        StepTrace(
            run_id="run-xss",
            step=1,
            agent_role="coordinator",
            model="mock-local-llm",
            retries=1,
            response_mode="json_schema",
            tool_name="read_file",
            prompt_tokens=100,
            completion_tokens=20,
            latency_ms=12.5,
            status="repaired",
            raw_output='<script>alert("xss")</script>{"thought":"x","action":"call_tool"}',
            error_detail="<b>err</b>",
        )
    )
    store.finish_run(
        RunSummary(
            run_id="run-xss",
            task="Check <script>alert(1)</script> safety",
            status="completed",
            final_answer="safe",
            steps=1,
            total_retries=1,
            total_tokens=120,
            total_latency_ms=12.5,
            model="mock-local-llm",
        )
    )


def test_viewer_endpoints_and_security(tmp_path: Path) -> None:
    db_path = tmp_path / "traces.db"
    _seed_db(db_path)

    # Matching benchmark file + non-matching decoy file
    (tmp_path / "bench_20261229T000000Z.json").write_text(
        json.dumps({"is_mock": True, "model": "mock-local-llm", "modes": []}),
        encoding="utf-8",
    )
    (tmp_path / "notes.json").write_text('{"secret": true}', encoding="utf-8")
    (tmp_path / "bench_bad.txt").write_text("ignore me", encoding="utf-8")

    client = TestClient(create_app(db_path=db_path, report_dir=tmp_path))

    # Index serves self-contained HTML with no innerHTML or external CDNs
    home = client.get("/")
    assert home.status_code == 200
    assert "text/html" in home.headers["content-type"]
    assert home.headers.get("x-content-type-options") == "nosniff"
    assert "innerHTML" not in home.text
    assert "https://" not in home.text
    assert "http://" not in home.text

    # /api/runs lists seeded run
    runs_resp = client.get("/api/runs")
    assert runs_resp.status_code == 200
    runs = runs_resp.json()["runs"]
    assert len(runs) == 1
    assert runs[0]["run_id"] == "run-xss"
    assert runs[0]["structured_mode"] == "auto"

    # /api/runs/{run_id} returns raw XSS text safely as JSON
    detail = client.get("/api/runs/run-xss")
    assert detail.status_code == 200
    payload = detail.json()
    assert payload["steps"][0]["response_mode"] == "json_schema"
    assert "<script>" in payload["steps"][0]["raw_output"]

    # Unknown run returns 404
    assert client.get("/api/runs/does-not-exist").status_code == 404

    # /api/benchmarks includes only bench_*.json files
    bench_resp = client.get("/api/benchmarks")
    assert bench_resp.status_code == 200
    reports = bench_resp.json()["reports"]
    assert [r["filename"] for r in reports] == ["bench_20261229T000000Z.json"]
