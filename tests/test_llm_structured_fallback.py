"""Tests for OpenAICompatClient structured-decoding fallback ladder and schema export."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from harness.llm import LLMConnectionError, OpenAICompatClient
from harness.schemas import ToolCallDecision
from harness.tools import ToolRegistry, register_tool

_OK_BODY = {
    "choices": [
        {"message": {"content": '{"thought":"ok","action":"final_answer","final_answer":"done"}'}}
    ],
    "usage": {"prompt_tokens": 12, "completion_tokens": 6},
}


def _response_format_type(payload: dict[str, Any]) -> str:
    rf = payload.get("response_format")
    if not rf:
        return "plain"
    return str(rf.get("type", "unknown"))


def test_auto_ladder_falls_back_schema_to_json_to_plain_and_caches() -> None:
    seen_types: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        rf_type = _response_format_type(body)
        seen_types.append(rf_type)
        if rf_type in ("json_schema", "json_object"):
            return httpx.Response(400, json={"error": f"{rf_type} unsupported"})
        return httpx.Response(200, json=_OK_BODY)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenAICompatClient(
            base_url="http://localhost:1234/v1",
            model="small-local",
            structured_mode="auto",
            client=http_client,
        )
        r1 = client.chat([{"role": "user", "content": "first"}])
        r2 = client.chat([{"role": "user", "content": "second"}])

    assert seen_types == ["json_schema", "json_object", "plain", "plain"]
    assert r1.response_mode == "plain"
    assert r2.response_mode == "plain"


def test_auto_ladder_stops_at_json_object_and_caches() -> None:
    seen_types: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        rf_type = _response_format_type(body)
        seen_types.append(rf_type)
        if rf_type == "json_schema":
            return httpx.Response(422, json={"error": "json_schema unsupported"})
        return httpx.Response(200, json=_OK_BODY)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenAICompatClient(model="local", structured_mode="auto", client=http_client)
        r1 = client.chat([{"role": "user", "content": "1"}])
        r2 = client.chat([{"role": "user", "content": "2"}])

    assert seen_types == ["json_schema", "json_object", "json_object"]
    assert r1.response_mode == "json_object"
    assert r2.response_mode == "json_object"


def test_explicit_schema_mode_raises_clear_error_when_rejected() -> None:
    seen_types: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_types.append(_response_format_type(body))
        return httpx.Response(400, json={"error": "response_format invalid"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenAICompatClient(model="local", structured_mode="schema", client=http_client)
        with pytest.raises(LLMConnectionError, match="--structured-mode auto"):
            client.chat([{"role": "user", "content": "hi"}])

    assert seen_types == ["json_schema"]


def test_explicit_json_and_off_modes() -> None:
    seen_types: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_types.append(_response_format_type(body))
        return httpx.Response(200, json=_OK_BODY)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenAICompatClient(model="local", structured_mode="auto", client=http_client)
        r_json = client.chat([{"role": "user", "content": "a"}], structured_mode="json")
        r_off = client.chat([{"role": "user", "content": "b"}], structured_mode="off")

    assert seen_types == ["json_object", "plain"]
    assert r_json.response_mode == "json_object"
    assert r_off.response_mode == "plain"


def test_response_format_schema_default_and_strict_tool_anyof() -> None:
    rf_default = ToolCallDecision.response_format_schema()
    assert rf_default["type"] == "json_schema"
    assert rf_default["json_schema"]["strict"] is True
    assert rf_default["json_schema"]["schema"]["additionalProperties"] is False

    reg = ToolRegistry()

    @register_tool(reg, read_only=True)
    def read_file(path: str) -> str:
        """Read file."""
        return path

    rf_strict = ToolCallDecision.response_format_schema(registry=reg, strict_tool_schema=True)
    branches = rf_strict["json_schema"]["schema"]["anyOf"]
    assert len(branches) == 2
    assert branches[0]["properties"]["tool_name"] == {"type": "string", "const": "read_file"}
    assert branches[0]["properties"]["tool_args"]["additionalProperties"] is False
    assert branches[1]["properties"]["action"] == {"type": "string", "const": "final_answer"}
