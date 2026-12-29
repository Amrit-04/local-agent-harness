"""Typer + Rich CLI for local-agent-harness."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from benchmarks.run_bench import run_comparison_benchmark
from harness.llm import LLMClient, LLMConnectionError, MockLLMClient, OpenAICompatClient
from harness.orchestrator import AgentOrchestrator
from harness.schemas import RunConfig, StepTrace
from harness.tracer import TraceStore

app = typer.Typer(
    name="harness",
    help="Lightweight local multi-agent sandbox and tool-call harness.",
    no_args_is_help=True,
)
console = Console()


def _status_style(status: str) -> str:
    return {
        "ok": "green",
        "completed": "green",
        "repaired": "yellow",
        "tool_error": "dark_orange",
        "failed": "red",
        "max_steps": "red",
        "running": "cyan",
    }.get(status, "white")


@app.command()
def run(
    task: str = typer.Argument(..., help="Task instruction for the agent."),
    base_url: str = typer.Option(
        "http://localhost:1234/v1", "--base-url", help="OpenAI-compatible API base URL."
    ),
    model: str = typer.Option(
        "local-model", "--model", help="Model name served by the backend."
    ),
    api_key: str = typer.Option(
        "not-needed", "--api-key", help="API key (unused by most local servers)."
    ),
    sandbox: Literal["subprocess", "docker"] = typer.Option(
        "subprocess", "--sandbox", help="Code execution backend."
    ),
    workspace: Path = typer.Option(
        Path.cwd(), "--workspace", help="Workspace directory jail for filesystem tools."
    ),
    max_steps: int = typer.Option(10, "--max-steps", help="Maximum orchestrator steps."),
    max_retries: int = typer.Option(
        3, "--max-retries", help="Max self-repair retries per step."
    ),
    timeout_s: float = typer.Option(
        15.0, "--timeout", help="Sandbox execution timeout in seconds."
    ),
    no_repair: bool = typer.Option(
        False, "--no-repair", help="Disable JSON extraction/cleanup and retry repair."
    ),
    multi_agent: bool = typer.Option(
        False, "--multi-agent", help="Enable coordinator delegate_task tool."
    ),
    mock: bool = typer.Option(
        False, "--mock", help="Use deterministic offline MockLLMClient."
    ),
    db: Optional[Path] = typer.Option(
        None, "--db", help="Path to SQLite trace database."
    ),
) -> None:
    """Run an agent task with tool-calling, sandboxing, self-repair, and tracing."""
    client: LLMClient
    if mock:
        client = MockLLMClient(model="mock-local-llm", inject_faults=True)
    else:
        client = OpenAICompatClient(
            base_url=base_url,
            model=model,
            api_key=api_key,
            temperature=0.0,
        )

    config = RunConfig(
        base_url=base_url,
        model=client.model,
        api_key=api_key,
        max_steps=max_steps,
        max_retries=max_retries,
        sandbox_mode=sandbox,
        workspace_dir=workspace,
        timeout_s=timeout_s,
        multi_agent=multi_agent,
        enable_repair=not no_repair,
        db_path=db,
    )

    def _on_step(step: StepTrace) -> None:
        style = _status_style(step.status)
        tool_label = step.tool_name or "final_answer"
        retry_note = f" retries={step.retries}" if step.retries else ""
        err_note = f" | {step.error_detail}" if step.error_detail else ""
        console.print(
            f"[dim]step {step.step}[/dim] [{style}]{step.status:<10}[/{style}] "
            f"[cyan]{step.agent_role}[/cyan] -> {tool_label}{retry_note} "
            f"({step.latency_ms:.1f} ms){err_note}"
        )

    orch = AgentOrchestrator(client, config, on_step=_on_step)
    try:
        summary = orch.run(task)
    except LLMConnectionError as exc:
        console.print(Panel(str(exc), title="LLM Connection Error", border_style="red"))
        raise typer.Exit(code=1)
    finally:
        if isinstance(client, OpenAICompatClient):
            client.close()

    style = _status_style(summary.status)
    body = summary.final_answer or "(no final answer)"
    meta = (
        f"run_id: [bold]{summary.run_id}[/bold] | status: [{style}]{summary.status}[/{style}] | "
        f"steps: {summary.steps} | retries: {summary.total_retries} | "
        f"tokens: {summary.total_tokens} | latency: {summary.total_latency_ms:.1f} ms"
    )
    console.print()
    console.print(Panel(f"{body}\n\n[dim]{meta}[/dim]", title="Run Summary", border_style=style))


@app.command()
def trace(
    run_id: str = typer.Argument(..., help="Run ID to inspect."),
    db: Optional[Path] = typer.Option(
        None, "--db", help="Path to SQLite trace database."
    ),
) -> None:
    """Display the step-by-step telemetry timeline for a run."""
    store = TraceStore(db)
    run_row = store.get_run(run_id)
    if run_row is None:
        console.print(f"[red]No run found with run_id='{run_id}' in {store.db_path}[/red]")
        raise typer.Exit(code=1)

    steps = store.get_steps(run_id)
    table = Table(title=f"Trace: {run_id} ({run_row['model']} | {run_row['status']})")
    table.add_column("Step", justify="right", style="dim")
    table.add_column("Role", style="cyan")
    table.add_column("Action / Tool")
    table.add_column("Retries", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Latency (ms)", justify="right")
    table.add_column("Status")
    table.add_column("Detail", overflow="fold")

    for row in steps:
        status = str(row["status"])
        style = _status_style(status)
        tokens = int(row["prompt_tokens"]) + int(row["completion_tokens"])
        detail = (row["error_detail"] or "")[:80]
        table.add_row(
            str(row["step"]),
            str(row["agent_role"]),
            str(row["tool_name"] or "final_answer"),
            str(row["retries"]),
            str(tokens),
            f"{float(row['latency_ms']):.1f}",
            f"[{style}]{status}[/{style}]",
            detail,
        )

    console.print(table)
    if run_row.get("final_answer"):
        console.print(f"[bold]Final Answer:[/bold] {run_row['final_answer']}")


@app.command()
def runs(
    limit: int = typer.Option(20, "--limit", help="Maximum number of recent runs to show."),
    db: Optional[Path] = typer.Option(
        None, "--db", help="Path to SQLite trace database."
    ),
) -> None:
    """List recent runs stored in SQLite."""
    store = TraceStore(db)
    rows = store.list_runs(limit=limit)
    if not rows:
        console.print(f"[dim]No runs recorded in {store.db_path}.[/dim]")
        return

    table = Table(title=f"Recent Runs ({store.db_path})")
    table.add_column("Run ID", style="bold")
    table.add_column("Status")
    table.add_column("Model", style="cyan")
    table.add_column("Steps", justify="right")
    table.add_column("Retries", justify="right")
    table.add_column("Latency (ms)", justify="right")
    table.add_column("Task", overflow="fold")

    for row in rows:
        status = str(row["status"])
        style = _status_style(status)
        task_text = str(row["task"])
        if len(task_text) > 55:
            task_text = task_text[:52] + "..."
        table.add_row(
            str(row["run_id"]),
            f"[{style}]{status}[/{style}]",
            str(row["model"]),
            str(row["steps"]),
            str(row["total_retries"]),
            f"{float(row['total_latency_ms']):.1f}",
            task_text,
        )
    console.print(table)


@app.command()
def bench(
    base_url: str = typer.Option(
        "http://localhost:1234/v1", "--base-url", help="OpenAI-compatible API base URL."
    ),
    model: str = typer.Option(
        "local-model", "--model", help="Model name served by the backend."
    ),
    api_key: str = typer.Option(
        "not-needed", "--api-key", help="API key (unused by most local servers)."
    ),
    sandbox: Literal["subprocess", "docker"] = typer.Option(
        "subprocess", "--sandbox", help="Code execution backend."
    ),
    max_steps: int = typer.Option(8, "--max-steps", help="Max steps per benchmark task."),
    max_retries: int = typer.Option(
        3, "--max-retries", help="Max self-repair retries per step."
    ),
    timeout_s: float = typer.Option(
        15.0, "--timeout", help="Sandbox timeout per execution in seconds."
    ),
    mock: bool = typer.Option(
        False, "--mock", help="Run deterministic offline self-repair regression check."
    ),
    db: Optional[Path] = typer.Option(
        None, "--db", help="Path to SQLite trace database."
    ),
) -> None:
    """Run the 12-task benchmark comparing with-repair vs. without-repair."""
    try:
        report, report_path = run_comparison_benchmark(
            db_path=db,
            sandbox_mode=sandbox,
            mock=mock,
            base_url=base_url,
            model=model,
            api_key=api_key,
            max_steps=max_steps,
            max_retries=max_retries,
            timeout_s=timeout_s,
        )
    except LLMConnectionError as exc:
        console.print(Panel(str(exc), title="LLM Connection Error", border_style="red"))
        raise typer.Exit(code=1)

    source_label = (
        "MOCK SELF-REPAIR REGRESSION CHECK (not real LLM performance)"
        if mock
        else f"REAL LOCAL LLM ({model})"
    )
    wr = report["with_repair"]
    nr = report["without_repair"]

    table = Table(title=f"Benchmark Summary — {source_label}")
    table.add_column("Metric")
    table.add_column("With Repair", justify="right", style="green")
    table.add_column("Without Repair", justify="right", style="yellow")

    table.add_row(
        "Tasks Passed",
        f"{wr['tasks_passed']}/{wr['tasks_total']} ({wr['pass_rate'] * 100:.1f}%)",
        f"{nr['tasks_passed']}/{nr['tasks_total']} ({nr['pass_rate'] * 100:.1f}%)",
    )
    table.add_row(
        "Repair Recovery Rate",
        f"{wr['repair_recovery_rate'] * 100:.1f}%",
        f"{nr['repair_recovery_rate'] * 100:.1f}%",
    )
    table.add_row(
        "Repaired Steps",
        str(wr["repaired_steps"]),
        str(nr["repaired_steps"]),
    )
    table.add_row(
        "Failed Steps",
        str(wr["failed_steps"]),
        str(nr["failed_steps"]),
    )
    table.add_row(
        "Avg Retries / Task",
        f"{wr['avg_retries_per_task']:.2f}",
        f"{nr['avg_retries_per_task']:.2f}",
    )
    table.add_row(
        "Avg Latency / Task (ms)",
        f"{wr['avg_latency_ms']:.1f}",
        f"{nr['avg_latency_ms']:.1f}",
    )
    table.add_row(
        "Total Tokens",
        str(wr["total_tokens"]),
        str(nr["total_tokens"]),
    )

    console.print(table)
    console.print(f"[dim]Report written to: {report_path}[/dim]")


if __name__ == "__main__":
    app()
