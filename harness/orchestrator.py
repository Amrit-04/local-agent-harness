"""Core step loop, self-repair retry logic, and lightweight multi-agent delegation."""

from __future__ import annotations

import json
import uuid
from typing import Any, Callable, Literal

from harness.llm import LLMClient
from harness.repair import (
    RepairValidationError,
    build_repair_prompt,
    validate_decision_with_info,
)
from harness.sandbox import SandboxExecutor, make_sandbox
from harness.schemas import (
    RunConfig,
    RunSummary,
    StepTrace,
    ToolCallDecision,
    ToolExecutionResult,
)
from harness.tools import ToolRegistry, build_default_registry, register_tool
from harness.tracer import TraceStore

WorkerRole = Literal["researcher", "coder", "verifier"]

ROLE_TOOL_PERMISSIONS: dict[str, list[str]] = {
    "researcher": ["read_file", "list_dir", "search_text"],
    "verifier": ["read_file", "list_dir", "search_text"],
    "coder": ["read_file", "list_dir", "search_text", "write_file", "run_python"],
}

FEW_SHOT_EXAMPLES = """Examples:
1) Calling a tool:
{"thought": "Inspect workspace files first.", "action": "call_tool", "tool_name": "list_dir", "tool_args": {"path": "."}, "final_answer": null}

2) Finishing with the final answer:
{"thought": "I have verified the result from Python output.", "action": "final_answer", "tool_name": null, "tool_args": {}, "final_answer": "Total revenue is 425.50."}"""


def build_system_prompt(role: str, registry: ToolRegistry, workspace_label: str = ".") -> str:
    """Build a crisp, compact system prompt tuned for 4B-14B local open-weight models."""
    tools_json = json.dumps(registry.prompt_schemas(), indent=2)
    role_guidance = {
        "coordinator": (
            "You are the Coordinator agent. Solve the task using the available tools, "
            "verifying important results before giving your final answer."
        ),
        "researcher": (
            "You are a read-only Researcher sub-agent. Inspect and search files to gather "
            "exact facts. You cannot modify files or execute code."
        ),
        "verifier": (
            "You are a read-only Verifier sub-agent. Inspect files and search outputs to "
            "check correctness and report discrepancies clearly. You cannot modify files or run code."
        ),
        "coder": (
            "You are a Coder sub-agent. Read, write, and test Python code inside the "
            "workspace to complete the delegated instruction."
        ),
    }.get(role, f"You are a {role} agent.")

    return (
        f"{role_guidance}\n\n"
        "STRICT OUTPUT CONTRACT:\n"
        "- Respond with ONLY a single valid JSON object matching the Decision schema below.\n"
        "- Do NOT wrap JSON in markdown code fences or add prose outside the JSON.\n"
        "- Do NOT emit <think> blocks outside the JSON.\n"
        "- Always use relative paths inside the workspace "
        f"('{workspace_label}'); absolute paths and '../' escapes are blocked.\n"
        "- run_python runs in isolated mode (-I); add `import sys; sys.path.insert(0, '.')` before importing local workspace modules.\n"
        "- If a tool returns an error, inspect the error and self-correct on the next step.\n\n"
        f"Decision JSON Schema:\n{json.dumps(ToolCallDecision.decision_json_schema(), indent=2)}\n\n"
        f"Available Tools:\n{tools_json}\n\n"
        f"{FEW_SHOT_EXAMPLES}"
    )


def _format_observation(result: ToolExecutionResult) -> str:
    payload = {
        "tool": result.tool_name,
        "ok": result.ok,
        "output": result.output,
        "error": result.error,
        "truncated": result.truncated,
    }
    return f"TOOL_RESULT: {json.dumps(payload)}"


class AgentOrchestrator:
    """Runs the tool-calling loop with self-repair, SQLite tracing, and optional delegation."""

    def __init__(
        self,
        client: LLMClient,
        config: RunConfig,
        *,
        tracer: TraceStore | None = None,
        sandbox: SandboxExecutor | None = None,
        registry: ToolRegistry | None = None,
        on_step: Callable[[StepTrace], None] | None = None,
    ) -> None:
        self.client = client
        self.config = config
        self.tracer = tracer or TraceStore(config.db_path)
        self.sandbox = sandbox or make_sandbox(config.sandbox_mode)
        self.base_registry = registry or build_default_registry(
            config.workspace_dir,
            self.sandbox,
            timeout_s=config.timeout_s,
            max_output_chars=config.max_output_chars,
        )
        self.on_step = on_step

    def _emit_step(self, trace: StepTrace) -> None:
        self.tracer.log_step(trace)
        if self.on_step is not None:
            self.on_step(trace)

    def _make_coordinator_registry(
        self,
        run_id: str,
        step_counter: list[int],
        totals: dict[str, Any],
    ) -> ToolRegistry:
        registry = self.base_registry.subset(self.base_registry.names())
        if not self.config.multi_agent:
            return registry

        @register_tool(registry, read_only=False)
        def delegate_task(role: WorkerRole, instruction: str) -> ToolExecutionResult:
            """Delegate a focused subtask to a scoped worker ('researcher', 'coder', or 'verifier')."""
            allowed = ROLE_TOOL_PERMISSIONS.get(role)
            if not allowed:
                return ToolExecutionResult(
                    tool_name="delegate_task",
                    ok=False,
                    error=(
                        f"Unknown worker role '{role}'. "
                        f"Allowed roles: {', '.join(ROLE_TOOL_PERMISSIONS)}."
                    ),
                )
            worker_registry = self.base_registry.subset(allowed)
            worker_budget = max(2, min(4, self.config.max_steps))
            status, answer = self._run_loop(
                run_id=run_id,
                task=instruction,
                role=role,
                registry=worker_registry,
                max_steps=worker_budget,
                step_counter=step_counter,
                totals=totals,
            )
            if status == "completed" and answer:
                return ToolExecutionResult(
                    tool_name="delegate_task",
                    ok=True,
                    output=f"[{role}] {answer}",
                )
            return ToolExecutionResult(
                tool_name="delegate_task",
                ok=False,
                output=answer or "",
                error=f"Worker '{role}' finished with status '{status}'.",
            )

        return registry

    def _request_valid_decision(
        self,
        messages: list[dict[str, str]],
        registry: ToolRegistry,
    ) -> tuple[ToolCallDecision | None, int, int, int, float, str, str, bool, str | None]:
        """Call LLM and validate decision, retrying up to max_retries when repair is enabled.

        Returns:
            (decision, retries, prompt_tokens, completion_tokens, latency_ms,
             last_raw_output, response_mode, extraction_repaired, error_detail)
        """
        max_attempts = (1 + self.config.max_retries) if self.config.enable_repair else 1
        retries = 0
        prompt_tokens = 0
        completion_tokens = 0
        latency_ms = 0.0
        last_raw = ""
        last_mode = "plain"
        last_error: str | None = None
        working_messages = list(messages)
        response_schema = ToolCallDecision.response_format_schema(
            registry=registry,
            strict_tool_schema=self.config.strict_tool_schema,
        )

        for attempt in range(max_attempts):
            resp = self.client.chat(
                working_messages,
                json_mode=self.config.structured_mode != "off",
                response_schema=response_schema,
                structured_mode=self.config.structured_mode,
            )
            last_raw = resp.content
            last_mode = resp.response_mode
            prompt_tokens += resp.prompt_tokens
            completion_tokens += resp.completion_tokens
            latency_ms += resp.latency_ms

            try:
                decision, applied_stages = validate_decision_with_info(
                    resp.content,
                    registry,
                    strict=not self.config.enable_repair,
                )
                return (
                    decision,
                    retries,
                    prompt_tokens,
                    completion_tokens,
                    latency_ms,
                    last_raw,
                    last_mode,
                    bool(applied_stages),
                    None if not applied_stages else f"auto-repaired: {', '.join(applied_stages)}",
                )
            except RepairValidationError as exc:
                last_error = str(exc)
                if attempt + 1 >= max_attempts:
                    break
                retries += 1
                working_messages.append({"role": "assistant", "content": resp.content})
                working_messages.append(
                    {
                        "role": "user",
                        "content": build_repair_prompt(last_error, registry.names()),
                    }
                )

        return (
            None,
            retries,
            prompt_tokens,
            completion_tokens,
            latency_ms,
            last_raw,
            last_mode,
            False,
            last_error,
        )

    def _run_loop(
        self,
        *,
        run_id: str,
        task: str,
        role: str,
        registry: ToolRegistry,
        max_steps: int,
        step_counter: list[int],
        totals: dict[str, Any],
    ) -> tuple[Literal["completed", "failed", "max_steps"], str | None]:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": build_system_prompt(role, registry)},
            {"role": "user", "content": task},
        ]

        for _ in range(max_steps):
            step_counter[0] += 1
            step_num = step_counter[0]

            (
                decision,
                retries,
                p_toks,
                c_toks,
                latency_ms,
                raw_out,
                response_mode,
                auto_repaired,
                err_detail,
            ) = self._request_valid_decision(messages, registry)

            totals["retries"] += retries
            totals["tokens"] += p_toks + c_toks
            totals["latency_ms"] += latency_ms

            if decision is None:
                trace = StepTrace(
                    run_id=run_id,
                    step=step_num,
                    agent_role=role,
                    model=self.client.model,
                    retries=retries,
                    response_mode=response_mode,
                    tool_name=None,
                    prompt_tokens=p_toks,
                    completion_tokens=c_toks,
                    latency_ms=latency_ms,
                    status="failed",
                    raw_output=raw_out,
                    error_detail=err_detail,
                )
                self._emit_step(trace)
                return "failed", None

            was_repaired = retries > 0 or auto_repaired

            if decision.action == "final_answer":
                trace = StepTrace(
                    run_id=run_id,
                    step=step_num,
                    agent_role=role,
                    model=self.client.model,
                    retries=retries,
                    response_mode=response_mode,
                    tool_name=None,
                    prompt_tokens=p_toks,
                    completion_tokens=c_toks,
                    latency_ms=latency_ms,
                    status="repaired" if was_repaired else "ok",
                    raw_output=raw_out,
                    error_detail=err_detail,
                )
                self._emit_step(trace)
                return "completed", decision.final_answer

            assert decision.tool_name is not None
            result = registry.execute(
                decision.tool_name,
                decision.tool_args,
                max_output_chars=self.config.max_output_chars,
            )
            step_status: Literal["ok", "repaired", "tool_error", "failed"]
            step_error = err_detail
            if not result.ok:
                step_status = "tool_error"
                step_error = result.error
            elif was_repaired:
                step_status = "repaired"
            else:
                step_status = "ok"

            trace = StepTrace(
                run_id=run_id,
                step=step_num,
                agent_role=role,
                model=self.client.model,
                retries=retries,
                response_mode=response_mode,
                tool_name=decision.tool_name,
                prompt_tokens=p_toks,
                completion_tokens=c_toks,
                latency_ms=latency_ms + result.duration_ms,
                status=step_status,
                raw_output=raw_out,
                error_detail=step_error,
            )
            self._emit_step(trace)

            messages.append({"role": "assistant", "content": decision.model_dump_json()})
            messages.append({"role": "user", "content": _format_observation(result)})

        return "max_steps", None

    def run(self, task: str, *, run_id: str | None = None) -> RunSummary:
        """Execute ``task`` end-to-end, recording full telemetry in SQLite."""
        rid = run_id or uuid.uuid4().hex[:12]
        self.tracer.start_run(
            rid,
            task,
            self.client.model,
            sandbox_mode=self.sandbox.mode,
            multi_agent=self.config.multi_agent,
            enable_repair=self.config.enable_repair,
            structured_mode=self.config.structured_mode,
        )

        step_counter = [0]
        totals: dict[str, Any] = {"retries": 0, "tokens": 0, "latency_ms": 0.0}
        coordinator_registry = self._make_coordinator_registry(rid, step_counter, totals)

        status, final_answer = self._run_loop(
            run_id=rid,
            task=task,
            role="coordinator",
            registry=coordinator_registry,
            max_steps=self.config.max_steps,
            step_counter=step_counter,
            totals=totals,
        )

        summary = RunSummary(
            run_id=rid,
            task=task,
            status=status,
            final_answer=final_answer,
            steps=step_counter[0],
            total_retries=totals["retries"],
            total_tokens=totals["tokens"],
            total_latency_ms=totals["latency_ms"],
            model=self.client.model,
        )
        self.tracer.finish_run(summary)
        return summary
