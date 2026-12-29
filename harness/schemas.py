"""Core Pydantic schemas and validation rules for local-agent-harness."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class ToolCallDecision(BaseModel):
    """Structured decision emitted by the model at every step."""

    thought: str
    action: Literal["call_tool", "final_answer"]
    tool_name: str | None = None
    tool_args: dict[str, Any] = Field(default_factory=dict)
    final_answer: str | None = None

    @model_validator(mode="after")
    def validate_action_fields(self) -> ToolCallDecision:
        if self.action == "call_tool":
            if not isinstance(self.tool_name, str) or not self.tool_name.strip():
                raise ValueError(
                    "When action is 'call_tool', 'tool_name' must be a non-empty string."
                )
            self.tool_name = self.tool_name.strip()
        elif self.action == "final_answer":
            if not isinstance(self.final_answer, str) or not self.final_answer.strip():
                raise ValueError(
                    "When action is 'final_answer', 'final_answer' must be a non-empty string."
                )
            self.final_answer = self.final_answer.strip()
        return self


class ToolExecutionResult(BaseModel):
    """Result returned by executing a registered tool."""

    tool_name: str
    ok: bool
    output: str = ""
    error: str | None = None
    duration_ms: float = 0.0
    truncated: bool = False


class StepTrace(BaseModel):
    """Telemetry record for a single orchestrator step."""

    run_id: str
    step: int
    agent_role: str = "coordinator"
    model: str
    retries: int = 0
    tool_name: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    status: Literal["ok", "repaired", "tool_error", "failed"]
    raw_output: str = ""
    error_detail: str | None = None


class RunConfig(BaseModel):
    """Configuration for a single agent run."""

    base_url: str = "http://localhost:1234/v1"
    model: str = "local-model"
    api_key: str = "not-needed"
    max_steps: int = Field(default=10, ge=1)
    max_retries: int = Field(default=3, ge=0)
    sandbox_mode: Literal["subprocess", "docker"] = "subprocess"
    workspace_dir: Path = Field(default_factory=Path.cwd)
    timeout_s: float = Field(default=15.0, gt=0)
    max_output_chars: int = Field(default=4000, ge=100)
    multi_agent: bool = False
    enable_repair: bool = True
    temperature: float = 0.0
    db_path: Path | None = None


class RunSummary(BaseModel):
    """Summary returned and stored when an agent run finishes."""

    run_id: str
    task: str
    status: Literal["completed", "failed", "max_steps"]
    final_answer: str | None = None
    steps: int = 0
    total_retries: int = 0
    total_tokens: int = 0
    total_latency_ms: float = 0.0
    model: str = ""
