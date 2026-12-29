"""Core Pydantic schemas and validation rules for local-agent-harness."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field, model_validator

if TYPE_CHECKING:
    from harness.tools import ToolRegistry

StructuredMode = Literal["auto", "schema", "json", "off"]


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

    @classmethod
    def decision_json_schema(cls) -> dict[str, Any]:
        """Return the flat OpenAI-strict-compatible JSON Schema for a decision."""
        return {
            "type": "object",
            "additionalProperties": False,
            "required": ["thought", "action", "tool_name", "tool_args", "final_answer"],
            "properties": {
                "thought": {"type": "string"},
                "action": {"type": "string", "enum": ["call_tool", "final_answer"]},
                "tool_name": {"type": ["string", "null"]},
                "tool_args": {"type": "object"},
                "final_answer": {"type": ["string", "null"]},
            },
        }

    @classmethod
    def response_format_schema(
        cls,
        *,
        registry: ToolRegistry | None = None,
        strict_tool_schema: bool = False,
    ) -> dict[str, Any]:
        """Export an OpenAI-style ``response_format`` dict for ``json_schema`` decoding."""
        if strict_tool_schema and registry is not None and registry.names():
            branches: list[dict[str, Any]] = []
            for spec in registry.prompt_schemas():
                params = dict(spec["parameters"])
                params.setdefault("type", "object")
                params.setdefault("properties", {})
                params["additionalProperties"] = False
                branches.append(
                    {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["thought", "action", "tool_name", "tool_args", "final_answer"],
                        "properties": {
                            "thought": {"type": "string"},
                            "action": {"type": "string", "const": "call_tool"},
                            "tool_name": {"type": "string", "const": spec["name"]},
                            "tool_args": params,
                            "final_answer": {"type": "null"},
                        },
                    }
                )
            branches.append(
                {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["thought", "action", "tool_name", "tool_args", "final_answer"],
                    "properties": {
                        "thought": {"type": "string"},
                        "action": {"type": "string", "const": "final_answer"},
                        "tool_name": {"type": "null"},
                        "tool_args": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {},
                        },
                        "final_answer": {"type": "string"},
                    },
                }
            )
            schema: dict[str, Any] = {"anyOf": branches}
        else:
            schema = cls.decision_json_schema()

        return {
            "type": "json_schema",
            "json_schema": {
                "name": "tool_call_decision",
                "strict": True,
                "schema": schema,
            },
        }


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
    response_mode: str = "plain"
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
    structured_mode: StructuredMode = "auto"
    strict_tool_schema: bool = False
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
