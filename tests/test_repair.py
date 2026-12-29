"""Tests for multi-stage JSON extraction, strict validation, and repair prompt builder."""

from __future__ import annotations

import json
import pytest

from harness.repair import (
    RepairValidationError,
    build_repair_prompt,
    extract_json_object,
    validate_decision,
    validate_decision_with_info,
)
from harness.tools import ToolRegistry, register_tool


def _make_test_registry() -> ToolRegistry:
    reg = ToolRegistry()

    @register_tool(reg, read_only=True)
    def read_file(path: str, max_lines: int = 200) -> str:
        """Read a file."""
        return path

    @register_tool(reg, read_only=False)
    def write_file(path: str, content: str) -> str:
        """Write a file."""
        return path

    return reg


def test_plain_json_valid() -> None:
    reg = _make_test_registry()
    raw = json.dumps(
        {
            "thought": "Read config.",
            "action": "call_tool",
            "tool_name": "read_file",
            "tool_args": {"path": "a.txt", "max_lines": 50},
        }
    )
    decision, stages = validate_decision_with_info(raw, reg)
    assert decision.action == "call_tool"
    assert decision.tool_name == "read_file"
    assert decision.tool_args == {"path": "a.txt", "max_lines": 50}
    assert stages == []


def test_fenced_json_extracted() -> None:
    reg = _make_test_registry()
    raw = (
        "Here is your next action:\n"
        "```json\n"
        '{"thought": "done", "action": "final_answer", "final_answer": "42"}\n'
        "```\n"
    )
    decision, stages = validate_decision_with_info(raw, reg)
    assert decision.action == "final_answer"
    assert decision.final_answer == "42"
    assert "strip_fence" in stages


def test_think_tags_and_trailing_commas() -> None:
    reg = _make_test_registry()
    raw = (
        "<think>\nLet's carefully read data.csv with {braces} inside thinking.\n</think>\n"
        'Sure! {"thought": "Read csv, please", "action": "call_tool", '
        '"tool_name": "read_file", "tool_args": {"path": "data.csv",},}'
    )
    extracted = extract_json_object(raw)
    assert json.loads(extracted)["tool_args"]["path"] == "data.csv"

    decision, stages = validate_decision_with_info(raw, reg)
    assert decision.tool_name == "read_file"
    assert "strip_think" in stages
    assert "strip_trailing_comma" in stages


def test_strict_mode_rejects_fenced_output() -> None:
    reg = _make_test_registry()
    raw = '```json\n{"thought": "done", "action": "final_answer", "final_answer": "ok"}\n```'
    with pytest.raises(RepairValidationError):
        validate_decision(raw, reg, strict=True)


def test_missing_required_field_rejected() -> None:
    reg = _make_test_registry()
    # action == call_tool without tool_name
    raw = json.dumps({"thought": "oops", "action": "call_tool", "tool_args": {"path": "a"}})
    with pytest.raises(RepairValidationError, match="tool_name"):
        validate_decision(raw, reg)

    # action == final_answer without final_answer
    raw2 = json.dumps({"thought": "done", "action": "final_answer"})
    with pytest.raises(RepairValidationError, match="final_answer"):
        validate_decision(raw2, reg)


def test_wrong_arg_type_rejected_strictly() -> None:
    reg = _make_test_registry()
    # String passed for int max_lines
    raw = json.dumps(
        {
            "thought": "read",
            "action": "call_tool",
            "tool_name": "read_file",
            "tool_args": {"path": "a.txt", "max_lines": "200"},
        }
    )
    with pytest.raises(RepairValidationError, match="max_lines"):
        validate_decision(raw, reg)


def test_extra_unexpected_arg_rejected() -> None:
    reg = _make_test_registry()
    raw = json.dumps(
        {
            "thought": "read",
            "action": "call_tool",
            "tool_name": "read_file",
            "tool_args": {"path": "a.txt", "encoding": "latin-1"},
        }
    )
    with pytest.raises(RepairValidationError, match="encoding"):
        validate_decision(raw, reg)


def test_unknown_tool_rejected_with_allowed_list() -> None:
    reg = _make_test_registry()
    raw = json.dumps(
        {
            "thought": "bad tool",
            "action": "call_tool",
            "tool_name": "delete_everything",
            "tool_args": {},
        }
    )
    with pytest.raises(RepairValidationError, match="read_file") as exc_info:
        validate_decision(raw, reg)
    assert "Unknown tool 'delete_everything'" in str(exc_info.value)


def test_unrecoverable_garbage_rejected() -> None:
    reg = _make_test_registry()
    with pytest.raises(RepairValidationError):
        validate_decision("totally not json at all", reg)
    with pytest.raises(RepairValidationError):
        validate_decision('{"thought": "broken", "action": ', reg)
    with pytest.raises(RepairValidationError):
        validate_decision("   ", reg)


def test_build_repair_prompt_includes_error_and_tools() -> None:
    prompt = build_repair_prompt("Unknown tool 'foo'", ["read_file", "run_python"])
    assert "Unknown tool 'foo'" in prompt
    assert "read_file" in prompt
    assert "run_python" in prompt
    assert "ONLY a single valid JSON object" in prompt
