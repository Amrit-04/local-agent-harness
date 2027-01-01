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
_BENCH_TAG_RE = re.compile(r"\[BENCH:([a-z0-9_]+)(?::fault=([a-z_]+))?\]")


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
    return url if url.endswith("/chat/completions") else f"{url}/chat/completions"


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
            hint = ""
            if requested in ("schema", "json") and resp.status_code in (400, 422):
                hint = (
                    f"\nHint: backend rejected forced structured_mode='{requested}'. "
                    "Use '--structured-mode auto' to fall back automatically."
                )
            raise LLMConnectionError(
                f"LLM server returned HTTP {resp.status_code} from {self.endpoint}: "
                f"{resp.text[:500]}{hint}"
            )

        if requested == "auto" and json_mode:
            self._cached_mode = effective_mode

        data = resp.json()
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
            latency_ms=(time.perf_counter() - start) * 1000,
            response_mode=effective_mode,
        )


ScriptItem = str | Callable[[list[dict[str, str]]], str]


def _call(thought: str, tool_name: str, **tool_args: Any) -> dict[str, Any]:
    return {
        "thought": thought,
        "action": "call_tool",
        "tool_name": tool_name,
        "tool_args": tool_args,
    }


def _final(thought: str, answer: str) -> dict[str, Any]:
    return {"thought": thought, "action": "final_answer", "final_answer": answer}


def _wrap_fault(decision: dict[str, Any], fault: str) -> str:
    """Apply a realistic small-LLM formatting or schema fault to a JSON decision."""
    clean_json = json.dumps(decision)
    if fault == "think_and_fence":
        return f"<think>\nPlanning next step.\n</think>\n```json\n{clean_json}\n```"
    if fault == "trailing_comma":
        pairs = []
        for k, v in decision.items():
            if isinstance(v, dict) and v:
                inner = ", ".join(f"{json.dumps(ik)}: {json.dumps(iv)}" for ik, iv in v.items())
                pairs.append(f"{json.dumps(k)}: {{{inner},}}")
            else:
                pairs.append(f"{json.dumps(k)}: {json.dumps(v)}")
        return "{" + ", ".join(pairs) + ",}"
    if fault == "prose_wrapper":
        return f"Executing next step:\n{clean_json}\nHope that helps!"
    if fault == "wrong_arg_type":
        bad = dict(decision)
        bad_args = dict(bad.get("tool_args") or {})
        key, val = {
            "read_file": ("max_lines", "200"),
            "run_python": ("code", 12345),
            "write_file": ("content", ["not", "a", "string"]),
        }.get(str(bad.get("tool_name")), ("extra_unexpected", True))
        bad_args[key] = val
        bad["tool_args"] = bad_args
        return json.dumps(bad)
    if fault == "missing_field":
        if decision.get("action") == "call_tool":
            return json.dumps(
                {
                    "thought": decision.get("thought", "calling tool"),
                    "action": "call_tool",
                    "tool_args": decision.get("tool_args", {}),
                }
            )
        return json.dumps({"thought": "done", "action": "final_answer"})
    if fault == "unknown_tool":
        return json.dumps({**decision, "tool_name": "read_text_file_v2"})
    if fault == "broken_json":
        return '{"thought": "starting step", "action": "call_tool", "tool_name": '
    return clean_json


_BENCH_STEPS: dict[str, list[dict[str, Any] | str]] = {
    "csv_revenue_sum": [
        _call(
            "Compute total revenue from sales.csv.",
            "run_python",
            code="import csv\nwith open('sales.csv', encoding='utf-8') as f:\n    t = sum(float(r['qty']) * float(r['price']) for r in csv.DictReader(f))\nprint(f'{t:.2f}')",
        ),
        "FINAL_FROM_OBS",
    ],
    "csv_top_category": [
        _call(
            "Aggregate revenue by category.",
            "run_python",
            code="import csv\nfrom collections import defaultdict\nt = defaultdict(float)\nfor r in csv.DictReader(open('sales.csv', encoding='utf-8')):\n    t[r['category']] += float(r['qty']) * float(r['price'])\nk, v = max(t.items(), key=lambda kv: kv[1])\nprint(f'{k}:{v:.2f}')",
        ),
        "FINAL_FROM_OBS",
    ],
    "bugfix_discount": [
        _call("Inspect pricing.py.", "read_file", path="pricing.py", max_lines=100),
        _call(
            "Fix discount sign bug.",
            "write_file",
            path="pricing.py",
            content="def apply_discount(price: float, percent: float) -> float:\n    if not 0 <= percent <= 100:\n        raise ValueError('percent must be between 0 and 100')\n    return round(price * (1 - percent / 100.0), 2)\n",
        ),
        _call(
            "Verify pricing.py.",
            "run_python",
            code="import sys; sys.path.insert(0, '.')\nfrom pricing import apply_discount\nassert apply_discount(100, 20) == 80.0 and apply_discount(50, 10) == 45.0\nprint('pricing_fixed_ok')",
        ),
        _final("Checks passed.", "Fixed pricing.py (apply_discount). Checks: pricing_fixed_ok"),
    ],
    "bugfix_palindrome": [
        _call("Inspect text_utils.py.", "read_file", path="text_utils.py", max_lines=100),
        _call(
            "Normalize palindrome check.",
            "write_file",
            path="text_utils.py",
            content="def is_palindrome(text: str) -> bool:\n    c = ''.join(ch.lower() for ch in text if ch.isalnum())\n    return c == c[::-1]\n",
        ),
        _call(
            "Verify text_utils.py.",
            "run_python",
            code="import sys; sys.path.insert(0, '.')\nfrom text_utils import is_palindrome\nassert is_palindrome('A man, a plan, a canal: Panama') and not is_palindrome('hello')\nprint('palindrome_fixed_ok')",
        ),
        _final("Checks passed.", "Fixed is_palindrome in text_utils.py. Checks: palindrome_fixed_ok"),
    ],
    "regex_error_ips": [
        _call("Search app.log for ERROR lines.", "search_text", pattern="ERROR", path="app.log"),
        _call(
            "Extract sorted unique ERROR IPs.",
            "run_python",
            code=r"import re; ips = {ip for line in open('app.log', encoding='utf-8') if 'ERROR' in line for ip in re.findall(r'\b(?:\d{1,3}\.){3}\d{1,3}\b', line)}; print(','.join(sorted(ips)))",
        ),
        "FINAL_FROM_OBS",
    ],
    "regex_request_ids": [
        _call(
            "Count unique HTTP 500 request IDs.",
            "run_python",
            code=r"import re; ids = {m.group(1) for line in open('http.log', encoding='utf-8') if 'status=500' in line and (m := re.search(r'req_id=([A-Z0-9-]+)', line))}; print(f'count={len(ids)}')",
        ),
        "FINAL_FROM_OBS",
    ],
    "stats_summary": [
        _call(
            "Compute mean, median, and sample stdev.",
            "run_python",
            code="import statistics as s; v = [float(x) for x in open('values.txt', encoding='utf-8') if x.strip()]; print(f'mean={s.mean(v):.2f},median={s.median(v):.2f},stdev={s.stdev(v):.2f}')",
        ),
        "FINAL_FROM_OBS",
    ],
    "stats_outliers": [
        _call(
            "Detect IQR outliers.",
            "run_python",
            code="import csv, statistics as s; v = [float(r['reading']) for r in csv.DictReader(open('sensors.csv', encoding='utf-8'))]; q1, _, q3 = s.quantiles(v, n=4); iqr = q3 - q1; o = sorted(x for x in v if x < q1 - 1.5*iqr or x > q3 + 1.5*iqr); print(','.join(str(int(x) if x.is_integer() else x) for x in o))",
        ),
        "FINAL_FROM_OBS",
    ],
    "pipeline_transform": [
        _call("Read raw_users.txt.", "read_file", path="raw_users.txt", max_lines=100),
        _call(
            "Write users_clean.json.",
            "write_file",
            path="users_clean.json",
            content='["alice", "bob", "charlie", "diana"]\n',
        ),
        _call(
            "Verify users_clean.json.",
            "run_python",
            code="import json; print(f'written:{len(json.load(open(\"users_clean.json\", encoding=\"utf-8\")))}')",
        ),
        _final("Pipeline done.", "Created users_clean.json with 4 normalized sorted usernames."),
    ],
    "pipeline_merge_config": [
        _call(
            "Merge JSON config files.",
            "run_python",
            code="import json\nb = json.load(open('base.json', encoding='utf-8'))\nb.update(json.load(open('override.json', encoding='utf-8')))\njson.dump(b, open('merged.json', 'w', encoding='utf-8'), sort_keys=True, indent=2)\nprint('merged_ok')",
        ),
        _final("Merge done.", "Merged base.json and override.json into merged.json."),
    ],
    "missing_file_recovery": [
        _call("Try primary.txt.", "read_file", path="primary.txt", max_lines=50),
        _call("Fall back to backup.txt.", "read_file", path="backup.txt", max_lines=50),
        "FINAL_FROM_OBS",
    ],
    "codegen_unit_assert": [
        _call(
            "Write fib.py.",
            "write_file",
            path="fib.py",
            content="def fib(n: int) -> int:\n    if n < 0:\n        raise ValueError('n must be non-negative')\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
        ),
        _call(
            "Run fib.py assertions.",
            "run_python",
            code="import sys; sys.path.insert(0, '.')\nfrom fib import fib\nassert [fib(i) for i in range(8)] == [0, 1, 1, 2, 3, 5, 8, 13] and fib(10) == 55\nprint('fib_ok:55')",
        ),
        _final("Assertions passed.", "Implemented fib.py and verified fib(10)=55 (fib_ok:55)."),
    ],
}


def _last_tool_output(messages: list[dict[str, str]]) -> str:
    for msg in reversed(messages):
        content = msg.get("content", "")
        if msg.get("role") == "user" and content.startswith("TOOL_RESULT:"):
            try:
                parsed = json.loads(content[len("TOOL_RESULT:") :].strip())
                if isinstance(parsed, dict):
                    return (parsed.get("output") or "").strip()
            except json.JSONDecodeError:
                return ""
    return ""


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
        return "json_schema" if requested in ("auto", "schema") else "json_object"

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

        prompt_len = sum(len(m.get("content", "")) for m in messages)
        return LLMResponse(
            content=content,
            prompt_tokens=max(1, prompt_len // 4),
            completion_tokens=max(1, len(content) // 4),
            latency_ms=(time.perf_counter() - start) * 1000,
            response_mode=effective_mode,
        )

    def _rule_based_reply(
        self,
        messages: list[dict[str, str]],
        *,
        effective_mode: EffectiveResponseMode = "plain",
    ) -> str:
        task_msg = next((m.get("content", "") for m in messages if m.get("role") == "user"), "")
        obs_count = sum(
            1
            for m in messages
            if m.get("role") == "user" and m.get("content", "").startswith("TOOL_RESULT:")
        )
        is_repair_retry = bool(
            messages
            and messages[-1].get("role") == "user"
            and "Your previous output failed validation." in messages[-1].get("content", "")
        )

        match = _BENCH_TAG_RE.search(task_msg)
        if match:
            task_id, fault = match.group(1), match.group(2) or "none"
            steps = _BENCH_STEPS.get(task_id)
            if steps:
                idx = min(obs_count, len(steps) - 1)
                step_spec = steps[idx]
                clean = (
                    _final("Reporting verified tool output.", _last_tool_output(messages) or "completed")
                    if step_spec == "FINAL_FROM_OBS"
                    else dict(step_spec)
                )
                # Constrained json_schema prevents syntax faults; semantic faults still require repair.py.
                should_inject = (
                    self.inject_faults
                    and idx == 0
                    and not is_repair_retry
                    and fault != "none"
                    and not (effective_mode == "json_schema" and fault in _SYNTAX_FAULTS)
                )
                return _wrap_fault(clean, fault) if should_inject else json.dumps(clean)

        if obs_count == 0:
            clean = _call("Inspect the workspace directory first.", "list_dir", path=".")
            return (
                _wrap_fault(clean, "think_and_fence")
                if self.inject_faults and not is_repair_retry
                else json.dumps(clean)
            )

        listing = _last_tool_output(messages) or "(empty)"
        return json.dumps(
            _final(
                "Summarize workspace inspection in mock mode.",
                f"[mock mode] Inspected workspace for task '{task_msg}'. Contents:\n{listing}",
            )
        )
