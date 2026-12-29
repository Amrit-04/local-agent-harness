"""OpenAI-compatible LLM client and deterministic mock client."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Literal, Protocol, Sequence

import httpx

from harness.schemas import StructuredMode, ToolCallDecision

EffectiveResponseMode = Literal["json_schema", "json_object", "plain"]
_AUTO_LADDER: tuple[EffectiveResponseMode, ...] = ("json_schema", "json_object", "plain")
_SYNTAX_FAULTS = frozenset({"think_and_fence", "trailing_comma", "prose_wrapper", "broken_json"})


@dataclass
class LLMResponse:
    """Normalized response from any LLM backend."""

    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    response_mode: str = "plain"


class LLMClient(Protocol):
    """Protocol implemented by real and mock LLM clients."""

    model: str

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = True,
        response_schema: dict[str, Any] | None = None,
        structured_mode: StructuredMode | None = None,
    ) -> LLMResponse: ...


class LLMConnectionError(RuntimeError):
    """Raised when the OpenAI-compatible server cannot be reached or times out."""


def _normalize_chat_url(base_url: str) -> str:
    url = base_url.strip().rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    return f"{url}/chat/completions"


class OpenAICompatClient:
    """Minimal httpx client for LM Studio, Ollama, vLLM, and OpenAI-compatible servers."""

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:1234/v1",
        model: str = "local-model",
        api_key: str = "not-needed",
        temperature: float = 0.0,
        timeout_s: float = 60.0,
        structured_mode: StructuredMode = "auto",
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url
        self.endpoint = _normalize_chat_url(base_url)
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.structured_mode: StructuredMode = structured_mode
        self._cached_mode: EffectiveResponseMode | None = None
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=timeout_s)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _build_payload(
        self,
        messages: list[dict[str, str]],
        mode: EffectiveResponseMode,
        response_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if mode == "json_schema":
            payload["response_format"] = (
                response_schema or ToolCallDecision.response_format_schema()
            )
        elif mode == "json_object":
            payload["response_format"] = {"type": "json_object"}
        return payload

    def _post(self, payload: dict[str, Any]) -> httpx.Response:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        try:
            return self._client.post(self.endpoint, json=payload, headers=headers)
        except httpx.ConnectError as exc:
            raise LLMConnectionError(
                f"Could not connect to LLM server at {self.base_url}.\n"
                "Start LM Studio (http://localhost:1234/v1), Ollama "
                "(http://localhost:11434/v1), or pass '--mock' to run offline."
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMConnectionError(
                f"Request to LLM server at {self.base_url} timed out after {self.timeout_s:.1f}s.\n"
                "Check that the model is loaded or increase timeout, or pass '--mock'."
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMConnectionError(
                f"HTTP error communicating with {self.base_url}: {exc}"
            ) from exc

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = True,
        response_schema: dict[str, Any] | None = None,
        structured_mode: StructuredMode | None = None,
    ) -> LLMResponse:
        start = time.perf_counter()
        requested: StructuredMode = structured_mode or self.structured_mode

        if not json_mode or requested == "off":
            candidates: tuple[EffectiveResponseMode, ...] = ("plain",)
        elif requested == "schema":
            candidates = ("json_schema",)
        elif requested == "json":
            candidates = ("json_object",)
        else:
            start_idx = _AUTO_LADDER.index(self._cached_mode) if self._cached_mode else 0
            candidates = _AUTO_LADDER[start_idx:]

        effective_mode: EffectiveResponseMode = candidates[0]
        resp: httpx.Response | None = None
        for idx, mode in enumerate(candidates):
            effective_mode = mode
            resp = self._post(self._build_payload(messages, mode, response_schema))
            if resp.status_code in (400, 422) and idx + 1 < len(candidates):
                continue
            break

        assert resp is not None
        if resp.status_code >= 400:
            body = resp.text[:500]
            hint = ""
            if requested in ("schema", "json") and resp.status_code in (400, 422):
                hint = (
                    f"\nHint: backend rejected forced structured_mode='{requested}'. "
                    "Use '--structured-mode auto' to fall back automatically."
                )
            raise LLMConnectionError(
                f"LLM server returned HTTP {resp.status_code} from {self.endpoint}: {body}{hint}"
            )

        if requested == "auto" and json_mode:
            self._cached_mode = effective_mode

        data = resp.json()
        latency_ms = (time.perf_counter() - start) * 1000
        try:
            content = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMConnectionError(
                f"Unexpected response format from LLM server: {str(data)[:400]}"
            ) from exc

        usage = data.get("usage") or {}
        return LLMResponse(
            content=content,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            latency_ms=latency_ms,
            response_mode=effective_mode,
        )


ScriptItem = str | Callable[[list[dict[str, str]]], str]

_BENCH_TAG_RE = re.compile(r"\[BENCH:([a-z0-9_]+)(?::fault=([a-z_]+))?\]")


def _wrap_fault(clean_decision: dict[str, Any], fault: str) -> str:
    """Apply a realistic small-LLM formatting or schema fault to a JSON decision."""
    clean_json = json.dumps(clean_decision)
    if fault == "think_and_fence":
        return (
            "<think>\nLet me reason carefully about the next tool call.\n</think>\n"
            f"Sure, here is the JSON:\n```json\n{clean_json}\n```"
        )
    if fault == "trailing_comma":
        parts: list[str] = []
        items = list(clean_decision.items())
        for k, v in items:
            if isinstance(v, dict) and v:
                inner = ", ".join(f"{json.dumps(ik)}: {json.dumps(iv)}" for ik, iv in v.items())
                parts.append(f"{json.dumps(k)}: {{{inner},}}")
            else:
                parts.append(f"{json.dumps(k)}: {json.dumps(v)}")
        return "{" + ", ".join(parts) + ",}"
    if fault == "prose_wrapper":
        return f"I will execute the next step now:\n{clean_json}\nHope that helps!"
    if fault == "wrong_arg_type":
        bad = dict(clean_decision)
        bad_args = dict(bad.get("tool_args") or {})
        if bad.get("tool_name") == "read_file":
            bad_args["max_lines"] = "200"  # str instead of int
        elif bad.get("tool_name") == "run_python":
            bad_args["code"] = 12345  # int instead of str
        elif bad.get("tool_name") == "write_file":
            bad_args["content"] = ["not", "a", "string"]  # list instead of str
        else:
            bad_args["extra_unexpected"] = True
        bad["tool_args"] = bad_args
        return json.dumps(bad)
    if fault == "missing_field":
        if clean_decision.get("action") == "call_tool":
            bad = {
                "thought": clean_decision.get("thought", "calling tool"),
                "action": "call_tool",
                "tool_args": clean_decision.get("tool_args", {}),
            }
        else:
            bad = {"thought": "done", "action": "final_answer"}
        return json.dumps(bad)
    if fault == "unknown_tool":
        bad = dict(clean_decision)
        bad["tool_name"] = "read_text_file_v2"
        return json.dumps(bad)
    if fault == "broken_json":
        return '{"thought": "starting step", "action": "call_tool", "tool_name": '
    return clean_json


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _extract_last_tool_result(messages: list[dict[str, str]]) -> dict[str, Any] | None:
    for msg in reversed(messages):
        if msg.get("role") == "user" and msg.get("content", "").startswith("TOOL_RESULT:"):
            raw = msg["content"][len("TOOL_RESULT:") :].strip()
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                return None
    return None


def _count_tool_results(messages: list[dict[str, str]]) -> int:
    return sum(
        1
        for msg in messages
        if msg.get("role") == "user" and msg.get("content", "").startswith("TOOL_RESULT:")
    )


def _has_recent_repair_prompt(messages: list[dict[str, str]]) -> bool:
    return bool(
        messages
        and messages[-1].get("role") == "user"
        and "Your previous output failed validation." in messages[-1].get("content", "")
    )


def _build_bench_steps(task_id: str) -> list[dict[str, Any]]:
    """Return deterministic tool-call steps for the 12 benchmark tasks."""
    if task_id == "csv_revenue_sum":
        return [
            {
                "thought": "Compute total revenue from sales.csv using Python.",
                "action": "call_tool",
                "tool_name": "run_python",
                "tool_args": {
                    "code": (
                        "import csv\n"
                        "with open('sales.csv', encoding='utf-8') as f:\n"
                        "    total = sum(float(r['qty']) * float(r['price']) for r in csv.DictReader(f))\n"
                        "print(f'{total:.2f}')"
                    )
                },
            },
            "FINAL_FROM_OBS",
        ]
    if task_id == "csv_top_category":
        return [
            {
                "thought": "Aggregate revenue by category from sales.csv.",
                "action": "call_tool",
                "tool_name": "run_python",
                "tool_args": {
                    "code": (
                        "import csv\n"
                        "from collections import defaultdict\n"
                        "totals = defaultdict(float)\n"
                        "with open('sales.csv', encoding='utf-8') as f:\n"
                        "    for r in csv.DictReader(f):\n"
                        "        totals[r['category']] += float(r['qty']) * float(r['price'])\n"
                        "top = max(totals.items(), key=lambda kv: kv[1])\n"
                        "print(f'{top[0]}:{top[1]:.2f}')"
                    )
                },
            },
            "FINAL_FROM_OBS",
        ]
    if task_id == "bugfix_discount":
        return [
            {
                "thought": "Read buggy pricing.py to inspect the discount calculation.",
                "action": "call_tool",
                "tool_name": "read_file",
                "tool_args": {"path": "pricing.py", "max_lines": 100},
            },
            {
                "thought": "Fix the sign bug so discount subtracts percentage instead of adding.",
                "action": "call_tool",
                "tool_name": "write_file",
                "tool_args": {
                    "path": "pricing.py",
                    "content": (
                        "def apply_discount(price: float, percent: float) -> float:\n"
                        "    if not 0 <= percent <= 100:\n"
                        "        raise ValueError('percent must be between 0 and 100')\n"
                        "    return round(price * (1 - percent / 100.0), 2)\n"
                    ),
                },
            },
            {
                "thought": "Verify fixed pricing.py with assertions.",
                "action": "call_tool",
                "tool_name": "run_python",
                "tool_args": {
                    "code": (
                        "import sys; sys.path.insert(0, '.')\n"
                        "from pricing import apply_discount\n"
                        "assert apply_discount(100, 20) == 80.0\n"
                        "assert apply_discount(50, 10) == 45.0\n"
                        "print('pricing_fixed_ok')"
                    )
                },
            },
            {
                "thought": "All checks passed.",
                "action": "final_answer",
                "final_answer": "Fixed pricing.py (apply_discount now subtracts percent). Checks: pricing_fixed_ok",
            },
        ]
    if task_id == "bugfix_palindrome":
        return [
            {
                "thought": "Read text_utils.py to locate the palindrome bug.",
                "action": "call_tool",
                "tool_name": "read_file",
                "tool_args": {"path": "text_utils.py", "max_lines": 100},
            },
            {
                "thought": "Normalize case and strip non-alphanumeric chars in is_palindrome.",
                "action": "call_tool",
                "tool_name": "write_file",
                "tool_args": {
                    "path": "text_utils.py",
                    "content": (
                        "def is_palindrome(text: str) -> bool:\n"
                        "    cleaned = ''.join(ch.lower() for ch in text if ch.isalnum())\n"
                        "    return cleaned == cleaned[::-1]\n"
                    ),
                },
            },
            {
                "thought": "Test is_palindrome on edge cases.",
                "action": "call_tool",
                "tool_name": "run_python",
                "tool_args": {
                    "code": (
                        "import sys; sys.path.insert(0, '.')\n"
                        "from text_utils import is_palindrome\n"
                        "assert is_palindrome('A man, a plan, a canal: Panama')\n"
                        "assert not is_palindrome('hello')\n"
                        "print('palindrome_fixed_ok')"
                    )
                },
            },
            {
                "thought": "Verification succeeded.",
                "action": "final_answer",
                "final_answer": "Fixed is_palindrome in text_utils.py. Checks: palindrome_fixed_ok",
            },
        ]
    if task_id == "regex_error_ips":
        return [
            {
                "thought": "Search app.log for ERROR lines.",
                "action": "call_tool",
                "tool_name": "search_text",
                "tool_args": {"pattern": "ERROR", "path": "app.log"},
            },
            {
                "thought": "Extract sorted unique IPv4 addresses from ERROR lines.",
                "action": "call_tool",
                "tool_name": "run_python",
                "tool_args": {
                    "code": (
                        "import re\n"
                        "ips = set()\n"
                        "with open('app.log', encoding='utf-8') as f:\n"
                        "    for line in f:\n"
                        "        if 'ERROR' in line:\n"
                        "            ips.update(re.findall(r'\\b(?:\\d{1,3}\\.){3}\\d{1,3}\\b', line))\n"
                        "print(','.join(sorted(ips)))"
                    )
                },
            },
            "FINAL_FROM_OBS",
        ]
    if task_id == "regex_request_ids":
        return [
            {
                "thought": "Count unique request IDs associated with HTTP 500 errors.",
                "action": "call_tool",
                "tool_name": "run_python",
                "tool_args": {
                    "code": (
                        "import re\n"
                        "ids = set()\n"
                        "with open('http.log', encoding='utf-8') as f:\n"
                        "    for line in f:\n"
                        "        if 'status=500' in line:\n"
                        "            m = re.search(r'req_id=([A-Z0-9-]+)', line)\n"
                        "            if m:\n"
                        "                ids.add(m.group(1))\n"
                        "print(f'count={len(ids)}')"
                    )
                },
            },
            "FINAL_FROM_OBS",
        ]
    if task_id == "stats_summary":
        return [
            {
                "thought": "Compute mean, median, and sample std dev for values.txt.",
                "action": "call_tool",
                "tool_name": "run_python",
                "tool_args": {
                    "code": (
                        "import statistics\n"
                        "vals = [float(x.strip()) for x in open('values.txt', encoding='utf-8') if x.strip()]\n"
                        "print(f'mean={statistics.mean(vals):.2f},median={statistics.median(vals):.2f},stdev={statistics.stdev(vals):.2f}')"
                    )
                },
            },
            "FINAL_FROM_OBS",
        ]
    if task_id == "stats_outliers":
        return [
            {
                "thought": "Detect IQR outliers in sensors.csv.",
                "action": "call_tool",
                "tool_name": "run_python",
                "tool_args": {
                    "code": (
                        "import csv, statistics\n"
                        "vals = [float(r['reading']) for r in csv.DictReader(open('sensors.csv', encoding='utf-8'))]\n"
                        "q1, _, q3 = statistics.quantiles(vals, n=4)\n"
                        "iqr = q3 - q1\n"
                        "outliers = sorted(v for v in vals if v < q1 - 1.5 * iqr or v > q3 + 1.5 * iqr)\n"
                        "print(','.join(str(int(v) if v.is_integer() else v) for v in outliers))"
                    )
                },
            },
            "FINAL_FROM_OBS",
        ]
    if task_id == "pipeline_transform":
        return [
            {
                "thought": "Read raw_users.txt first.",
                "action": "call_tool",
                "tool_name": "read_file",
                "tool_args": {"path": "raw_users.txt", "max_lines": 100},
            },
            {
                "thought": "Write sorted normalized JSON to users_clean.json.",
                "action": "call_tool",
                "tool_name": "write_file",
                "tool_args": {
                    "path": "users_clean.json",
                    "content": '["alice", "bob", "charlie", "diana"]\n',
                },
            },
            {
                "thought": "Verify users_clean.json exists and is valid.",
                "action": "call_tool",
                "tool_name": "run_python",
                "tool_args": {
                    "code": (
                        "import json\n"
                        "data = json.load(open('users_clean.json', encoding='utf-8'))\n"
                        "print(f'written:{len(data)}')"
                    )
                },
            },
            {
                "thought": "Pipeline complete.",
                "action": "final_answer",
                "final_answer": "Created users_clean.json with 4 normalized sorted usernames.",
            },
        ]
    if task_id == "pipeline_merge_config":
        return [
            {
                "thought": "Read base.json and override.json via Python and write merged.json.",
                "action": "call_tool",
                "tool_name": "run_python",
                "tool_args": {
                    "code": (
                        "import json\n"
                        "base = json.load(open('base.json', encoding='utf-8'))\n"
                        "override = json.load(open('override.json', encoding='utf-8'))\n"
                        "base.update(override)\n"
                        "with open('merged.json', 'w', encoding='utf-8') as f:\n"
                        "    json.dump(base, f, sort_keys=True, indent=2)\n"
                        "print('merged_ok')"
                    )
                },
            },
            {
                "thought": "Merge complete.",
                "action": "final_answer",
                "final_answer": "Merged base.json and override.json into merged.json.",
            },
        ]
    if task_id == "missing_file_recovery":
        return [
            {
                "thought": "Try reading primary config primary.txt.",
                "action": "call_tool",
                "tool_name": "read_file",
                "tool_args": {"path": "primary.txt", "max_lines": 50},
            },
            {
                "thought": "primary.txt was missing; fall back to backup.txt.",
                "action": "call_tool",
                "tool_name": "read_file",
                "tool_args": {"path": "backup.txt", "max_lines": 50},
            },
            "FINAL_FROM_OBS",
        ]
    if task_id == "codegen_unit_assert":
        return [
            {
                "thought": "Write fib.py implementing iterative fibonacci.",
                "action": "call_tool",
                "tool_name": "write_file",
                "tool_args": {
                    "path": "fib.py",
                    "content": (
                        "def fib(n: int) -> int:\n"
                        "    if n < 0:\n"
                        "        raise ValueError('n must be non-negative')\n"
                        "    a, b = 0, 1\n"
                        "    for _ in range(n):\n"
                        "        a, b = b, a + b\n"
                        "    return a\n"
                    ),
                },
            },
            {
                "thought": "Run unit assertions on fib.py.",
                "action": "call_tool",
                "tool_name": "run_python",
                "tool_args": {
                    "code": (
                        "import sys; sys.path.insert(0, '.')\n"
                        "from fib import fib\n"
                        "assert [fib(i) for i in range(8)] == [0, 1, 1, 2, 3, 5, 8, 13]\n"
                        "assert fib(10) == 55\n"
                        "print('fib_ok:55')"
                    )
                },
            },
            {
                "thought": "All assertions passed.",
                "action": "final_answer",
                "final_answer": "Implemented fib.py and verified fib(10)=55 (fib_ok:55).",
            },
        ]
    return []


class MockLLMClient:
    """Deterministic scripted or rule-based LLM client for tests and offline benchmarks."""

    def __init__(
        self,
        script: Sequence[ScriptItem] | None = None,
        *,
        model: str = "mock-local-llm",
        inject_faults: bool = True,
        structured_mode: StructuredMode = "auto",
    ) -> None:
        self.model = model
        self.inject_faults = inject_faults
        self.structured_mode: StructuredMode = structured_mode
        self._script = list(script) if script is not None else None
        self._script_index = 0
        self.calls = 0

    def _effective_mode(
        self, json_mode: bool, structured_mode: StructuredMode | None
    ) -> EffectiveResponseMode:
        requested = structured_mode or self.structured_mode
        if not json_mode or requested == "off":
            return "plain"
        if requested in ("auto", "schema"):
            return "json_schema"
        return "json_object"

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = True,
        response_schema: dict[str, Any] | None = None,
        structured_mode: StructuredMode | None = None,
    ) -> LLMResponse:
        start = time.perf_counter()
        self.calls += 1
        effective_mode = self._effective_mode(json_mode, structured_mode)
        prompt_text = "\n".join(m.get("content", "") for m in messages)

        if self._script is not None:
            if self._script_index >= len(self._script):
                raise RuntimeError(
                    f"MockLLMClient script exhausted after {len(self._script)} call(s)."
                )
            item = self._script[self._script_index]
            self._script_index += 1
            content = item(messages) if callable(item) else item
        else:
            content = self._rule_based_reply(messages, effective_mode=effective_mode)

        latency_ms = (time.perf_counter() - start) * 1000
        return LLMResponse(
            content=content,
            prompt_tokens=_estimate_tokens(prompt_text),
            completion_tokens=_estimate_tokens(content),
            latency_ms=latency_ms,
            response_mode=effective_mode,
        )

    def _rule_based_reply(
        self,
        messages: list[dict[str, str]],
        *,
        effective_mode: EffectiveResponseMode = "plain",
    ) -> str:
        task_msg = ""
        for msg in messages:
            if msg.get("role") == "user":
                task_msg = msg.get("content", "")
                break

        obs_count = _count_tool_results(messages)
        is_repair_retry = _has_recent_repair_prompt(messages)

        match = _BENCH_TAG_RE.search(task_msg)
        if match:
            task_id = match.group(1)
            fault = match.group(2) or "none"
            steps = _build_bench_steps(task_id)
            if steps:
                idx = min(obs_count, len(steps) - 1)
                step_spec = steps[idx]
                if step_spec == "FINAL_FROM_OBS":
                    last_obs = _extract_last_tool_result(messages) or {}
                    out = (last_obs.get("output") or "").strip()
                    clean = {
                        "thought": "Reporting the verified tool output.",
                        "action": "final_answer",
                        "final_answer": out or "completed",
                    }
                else:
                    clean = dict(step_spec)

                # Constrained json_schema decoding prevents syntax/wrapper faults up front,
                # while semantic faults (wrong_arg_type, missing_field, unknown_tool) still
                # need repair.py to validate and guide recovery.
                should_inject = (
                    self.inject_faults
                    and idx == 0
                    and not is_repair_retry
                    and fault != "none"
                    and not (effective_mode == "json_schema" and fault in _SYNTAX_FAULTS)
                )
                if should_inject:
                    return _wrap_fault(clean, fault)
                return json.dumps(clean)

        # Generic offline fallback for ad-hoc CLI `harness run "<task>" --mock`.
        if obs_count == 0:
            clean = {
                "thought": "Inspect the workspace directory first.",
                "action": "call_tool",
                "tool_name": "list_dir",
                "tool_args": {"path": "."},
            }
            if self.inject_faults and not is_repair_retry:
                return _wrap_fault(clean, "think_and_fence")
            return json.dumps(clean)

        last_obs = _extract_last_tool_result(messages) or {}
        listing = (last_obs.get("output") or "(empty)").strip()
        return json.dumps(
            {
                "thought": "Summarize the workspace inspection in mock mode.",
                "action": "final_answer",
                "final_answer": f"[mock mode] Inspected workspace for task '{task_msg}'. Contents:\n{listing}",
            }
        )
