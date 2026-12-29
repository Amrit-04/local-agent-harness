"""Minimal read-only FastAPI trace viewer for local-agent-harness."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

from harness.tracer import TraceStore

_VIEWER_HTML_PATH = Path(__file__).resolve().parent / "viewer.html"
_BENCH_FILE_RE = re.compile(r"^bench_[A-Za-z0-9._-]+\.json$")


def _load_benchmark_reports(report_dir: Path, *, limit: int = 10) -> list[dict[str, Any]]:
    """Read recent benchmark JSON reports strictly matching bench_*.json inside report_dir."""
    if not report_dir.exists() or not report_dir.is_dir():
        return []
    root = report_dir.resolve()
    candidates = sorted(
        (
            p
            for p in root.iterdir()
            if p.is_file() and _BENCH_FILE_RE.match(p.name) and p.resolve().is_relative_to(root)
        ),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    reports: list[dict[str, Any]] = []
    for path in candidates[:limit]:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict):
            payload.setdefault("filename", path.name)
            reports.append(payload)
    return reports


def create_app(
    db_path: Path | str | None = None,
    *,
    report_dir: Path | str | None = None,
) -> FastAPI:
    """Create the read-only FastAPI app backed by an existing SQLite trace DB."""
    store = TraceStore(db_path, read_only=True)
    bench_dir = Path(report_dir) if report_dir is not None else store.db_path.parent
    viewer_html = _VIEWER_HTML_PATH.read_text(encoding="utf-8")

    app = FastAPI(title="local-agent-harness trace viewer", docs_url=None, redoc_url=None)

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(
            content=viewer_html,
            headers={"X-Content-Type-Options": "nosniff"},
        )

    @app.get("/api/runs")
    def api_runs(limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
        return {
            "db_path": str(store.db_path),
            "runs": store.list_runs(limit=limit),
        }

    @app.get("/api/runs/{run_id}")
    def api_run_detail(run_id: str) -> dict[str, Any]:
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        return {
            "run": run,
            "steps": store.get_steps(run_id),
        }

    @app.get("/api/benchmarks")
    def api_benchmarks(limit: int = Query(default=5, ge=1, le=20)) -> dict[str, Any]:
        reports = _load_benchmark_reports(bench_dir, limit=limit)
        return {
            "report_dir": str(bench_dir),
            "latest": reports[0] if reports else None,
            "reports": reports,
        }

    return app


def serve(
    *,
    db_path: Path | str | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> None:
    """Start the uvicorn server serving the local trace viewer."""
    import uvicorn

    app = create_app(db_path=db_path)
    uvicorn.run(app, host=host, port=port, log_level="info")
