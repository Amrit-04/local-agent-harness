"""Multi-stage JSON extraction, strict schema validation, and repair prompt builder."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from harness.schemas import ToolCallDecision

if TYPE_CHECKING:
    from harness.tools import ToolRegistry

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)


class RepairValidationError(ValueError):
    """Raised when model output fails extraction or schema/tool validation."""

    def __init__(self, message: str, *, stage: str = "validation") -> None:
        super().__init__(message)
        self.stage = stage


def strip_think_blocks(raw: str) -> str:
    """Remove <think>...</think> reasoning blocks emitted by small reasoning models."""
    cleaned = _THINK_BLOCK_RE.sub("", raw)
    # Also handle an unclosed leading <think> block if a closing tag was truncated
    # only when a JSON object appears after </think>-less content? Keep conservative:
    return cleaned.strip()


def _strip_code_fences(text: str) -> str:
    """If the text contains markdown code fences, unwrap the first fenced block."""
    match = _CODE_FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    return text.strip()


def _find_balanced_object(text: str) -> str:
    """Extract the outermost balanced '{ ... }' substring respecting strings and escapes."""
    n = len(text)
    i = 0
    while i < n:
        start = text.find("{", i)
        if start == -1:
            break
        depth = 0
        in_string = False
        escaped = False
        for j in range(start, n):
            ch = text[j]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : j + 1]
        # This '{' never closed; try searching after it
        i = start + 1
    raise RepairValidationError(
        "No balanced JSON object '{...}' found in model output.",
        stage="extraction",
    )


def remove_trailing_commas(text: str) -> str:
    """Remove trailing commas before '}' or ']' outside of quoted strings."""
    out: list[str] = []
    in_string = False
    escaped = False
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch == ",":
            k = i + 1
            while k < n and text[k] in " \t\r\n":
                k += 1
            if k < n and text[k] in "}]":
                # Skip this trailing comma
                i += 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def extract_json_object_with_info(raw: str) -> tuple[str, list[str]]:
    """Extract a JSON object string and report which repair stages were applied."""
    if not raw or not raw.strip():
        raise RepairValidationError("Model output is empty.", stage="extraction")

    applied: list[str] = []
    cleaned = strip_think_blocks(raw)
    if cleaned != raw.strip():
        applied.append("strip_think")

    unfenced = _strip_code_fences(cleaned)
    if unfenced != cleaned:
        applied.append("strip_fence")

    candidate = _find_balanced_object(unfenced)
    if candidate != unfenced.strip():
        applied.append("extract_object")

    try:
        json.loads(candidate)
        return candidate, applied
    except json.JSONDecodeError:
        fixed = remove_trailing_commas(candidate)
        try:
            json.loads(fixed)
            applied.append("strip_trailing_comma")
            return fixed, applied
        except json.JSONDecodeError as exc:
            raise RepairValidationError(
                f"Invalid JSON syntax: {exc.msg} (line {exc.lineno}, col {exc.colno}).",
                stage="json_parse",
            ) from exc


def extract_json_object(raw: str) -> str:
    """Extract a JSON object string from messy LLM output.

    Stages:
    1. Strip <think>...</think> blocks.
    2. Strip markdown code fences (```json ... ``` or ``` ... ```).
    3. Locate the outermost balanced '{ ... }' substring respecting quotes/escapes.
    4. If standard json.loads fails, apply safe trailing-comma removal.
    """
    json_str, _ = extract_json_object_with_info(raw)
    return json_str


def _format_pydantic_error(exc: ValidationError, prefix: str = "") -> str:
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err.get("loc", ())) or "<root>"
        full_loc = f"{prefix}{loc}" if prefix else loc
        msg = err.get("msg", "validation error")
        err_type = err.get("type", "")
        if err_type:
            parts.append(f"{full_loc}: {msg} ({err_type})")
        else:
            parts.append(f"{full_loc}: {msg}")
    return "; ".join(parts)


def validate_decision(
    raw: str,
    registry: ToolRegistry,
    *,
    strict: bool = False,
) -> ToolCallDecision:
    """Parse raw model output and validate against ToolCallDecision and tool arg schemas.

    When ``strict=True``, disables multi-stage extraction/cleanup and requires raw
    text to be a clean JSON object directly parseable by ``json.loads``.
    """
    decision, _ = validate_decision_with_info(raw, registry, strict=strict)
    return decision


def validate_decision_with_info(
    raw: str,
    registry: ToolRegistry,
    *,
    strict: bool = False,
) -> tuple[ToolCallDecision, list[str]]:
    """Validate raw model output and return ``(decision, repair_stages_applied)``."""
    applied: list[str] = []
    if strict:
        if not raw or not raw.strip():
            raise RepairValidationError("Model output is empty.", stage="extraction")
        json_str = raw
    else:
        json_str, applied = extract_json_object_with_info(raw)

    try:
        payload: Any = json.loads(json_str)
    except json.JSONDecodeError as exc:
        raise RepairValidationError(
            f"Invalid JSON syntax: {exc.msg} (line {exc.lineno}, col {exc.colno}).",
            stage="json_parse",
        ) from exc

    if not isinstance(payload, dict):
        raise RepairValidationError(
            f"Expected a JSON object at top level, got {type(payload).__name__}.",
            stage="schema",
        )

    try:
        decision = ToolCallDecision.model_validate(payload)
    except ValidationError as exc:
        raise RepairValidationError(
            f"Decision schema error: {_format_pydantic_error(exc)}",
            stage="schema",
        ) from exc

    if decision.action == "call_tool":
        assert decision.tool_name is not None
        if not registry.has_tool(decision.tool_name):
            allowed = ", ".join(registry.names()) or "(none)"
            raise RepairValidationError(
                f"Unknown tool '{decision.tool_name}'. Allowed tools: {allowed}.",
                stage="tool_lookup",
            )
        spec = registry.get(decision.tool_name)
        try:
            validated_args = spec.args_model.model_validate(decision.tool_args)
        except ValidationError as exc:
            raise RepairValidationError(
                f"Invalid arguments for tool '{decision.tool_name}': "
                f"{_format_pydantic_error(exc, prefix='tool_args.')}",
                stage="tool_args",
            ) from exc
        decision.tool_args = validated_args.model_dump()

    return decision, applied


def build_repair_prompt(error_msg: str, allowed_tools: list[str]) -> str:
    """Build a concise, unambiguous retry instruction for the model."""
    tools_str = ", ".join(allowed_tools) if allowed_tools else "(none)"
    return (
        "Your previous output failed validation.\n"
        f"Error: {error_msg}\n"
        f"Allowed tool names: [{tools_str}]\n"
        "Respond with ONLY a single valid JSON object matching this schema "
        "(no prose, no markdown fences, no <think> tags):\n"
        '{"thought": "<brief reasoning>", "action": "call_tool" | "final_answer", '
        '"tool_name": "<name or null>", "tool_args": { ... }, "final_answer": "<text or null>"}'
    )
