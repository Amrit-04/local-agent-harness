# local-agent-harness

A lightweight, zero-bloat local multi-agent sandbox and tool-call harness in Python — **no LangChain, LlamaIndex, CrewAI, or heavy frameworks**.

## Why This Exists

Small local/open-weight LLMs (4B–14B via LM Studio, Ollama, llama.cpp, or vLLM) frequently fail in agent loops for predictable reasons:

- Wrapping JSON in `<think>...</think>` blocks, markdown fences, or prose
- Emitting trailing commas, truncated JSON, or missing required fields
- Passing wrong argument types (e.g. `"200"` for `int`), extra keys, or unknown tool names
- Running unsafe code without timeouts, output caps, or workspace path jails
- Lacking reproducible, non-LLM-judged benchmarks comparing scaffold layers

`local-agent-harness` wraps any OpenAI-compatible server with a structured-decoding capability fallback ladder, strict Pydantic validation + self-repair retries, isolated subprocess/Docker execution, jailed filesystem tools, SQLite telemetry, optional role-scoped multi-agent delegation, a zero-build read-only FastAPI trace viewer, and a 3-mode deterministic benchmark matrix.

## Architecture

```text
                       +--------------------------------+
                       |             cli.py             |
                       | run | trace | runs | bench|view|
                       +----------------+---------------+
                                        |
                                        v
+-------------------+     +---------------------------+     +------------------+
|    harness/llm    |<--->|   harness/orchestrator    |---->|  harness/tracer  |
| json_schema ->    |     |  Step Loop + Few-Shot     |     | SQLite (runs &   |
| json_object ->    |     |  Multi-Agent Delegation   |     | steps telemetry) |
| plain fallback    |     +------+-------------+------+     +--------+---------+
+-------------------+            |             |                     | (ro)
                                 v             v                     v
                       +-----------------+  +--------------------+  +--------------+
                       | harness/repair  |  |   harness/tools    |  |harness/viewer|
                       | <think> strip   |  | @register_tool     |  | FastAPI +    |
                       | fence unwrap    |  | strict Pydantic    |  | 1 HTML file  |
                       | balanced { ... }|  | workspace path jail|  +--------------+
                       | trailing commas |  +---------+----------+
                       | retry prompts   |            |
                       +-----------------+            v
                                            +--------------------+
                                            |  harness/sandbox   |
                                            | Subprocess (-I)    |
                                            | Docker (hardened)  |
                                            +--------------------+
```

## Quickstart

Requires **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/). Core CLI/runtime stays featherweight with zero web dependencies:

```bash
uv sync
```

### Offline Demo (No GPU / No Server)

```bash
uv run harness run "Inspect the workspace" --mock
```

### LM Studio / Ollama

```bash
# LM Studio (http://localhost:1234/v1)
uv run harness run "Summarize sales.csv and save a report to summary.txt" \
  --base-url http://localhost:1234/v1 \
  --model <your-loaded-model-id> \
  --workspace ./my-workspace

# Ollama (http://localhost:11434/v1)
uv run harness run "Fix the bug in app.py and verify with tests" \
  --base-url http://localhost:11434/v1 \
  --model qwen2.5-coder:7b \
  --workspace ./my-workspace
```

### Multi-Agent Mode

Enable `delegate_task(role, instruction)` with role-scoped permissions (`researcher` and `verifier` are read-only; `coder` can write and execute Python):

```bash
uv run harness run "Fix pricing.py and have verifier confirm the result" \
  --base-url http://localhost:11434/v1 \
  --model qwen2.5-coder:7b \
  --multi-agent \
  --workspace ./my-workspace
```

## Structured Decoding Ladder (`--structured-mode`)

OpenAI-compatible local servers differ in grammar-constrained JSON support. Control it via `--structured-mode`:

| Mode | Behavior |
| --- | --- |
| `auto` *(default)* | Tries `json_schema` → on HTTP 400/422 falls back to `json_object` → on HTTP 400/422 falls back to plain text. Caches the highest working mode for the session. |
| `schema` | Forces `response_format={"type": "json_schema", ...}` (raises a clear error if unsupported). |
| `json` | Forces `response_format={"type": "json_object"}`. |
| `off` | Disables `response_format` (prompt-only output). |

Every step records the effective `response_mode` (`json_schema`, `json_object`, or `plain`) in SQLite. `harness/repair.py` stays active as the safety net for semantic errors (unknown tool names, wrong arg types, missing fields, fallback cases).

## Optional Trace Viewer (`viewer` extra)

Install FastAPI + Uvicorn only if you want the local read-only web inspector (no Node/npm/build chain, no external CDNs, binds to `127.0.0.1` by default, renders all model/tool text via `textContent`):

```bash
uv sync --extra viewer
uv run harness view --port 8765
```

Routes: `GET /`, `GET /api/runs?limit=50`, `GET /api/runs/{run_id}`, `GET /api/benchmarks`.

## Docker Sandbox (Optional Hardening)

```bash
docker build -f Dockerfile.sandbox -t local-agent-harness-sandbox:latest .
uv run harness run "Compute summary stats from data.csv" \
  --sandbox docker \
  --base-url http://localhost:1234/v1 \
  --model <your-model> \
  --workspace ./my-workspace
```

## CLI Reference

| Command | Description |
| --- | --- |
| `harness run "<task>"` | Run a task (`--base-url`, `--model`, `--structured-mode`, `--no-repair`, `--sandbox`, `--workspace`, `--max-steps`, `--max-retries`, `--timeout`, `--multi-agent`, `--mock`, `--db`) |
| `harness trace <run_id>` | Rich step timeline including effective `response_mode`, retries, tokens, latency, and status |
| `harness runs` | List recent runs from SQLite (`--limit`, `--db`) |
| `harness bench` | Run the multi-mode benchmark matrix (`--modes off,repair,schema_repair`, `--max-tasks`, `--save-md`, `--mock`, `--base-url`, `--model`, `--sandbox`, `--db`) |
| `harness view` | Launch the read-only local FastAPI trace viewer (`--db`, `--host 127.0.0.1`, `--port 8765`) |

## Reproducible Benchmarks

`benchmarks/tasks.yaml` defines **12 deterministic tasks** across CSV aggregation, Python bug fixing, log regex extraction, summary statistics, multi-step file pipelines, missing-file recovery, and code generation — all verified **programmatically** (no LLM-as-judge).

### Mock Regression Check (Offline)

> **Note:** Real output from `uv run harness bench --mock --save-md` using `MockLLMClient`. Constrained `json_schema` mode suppresses syntax/wrapper faults (`think_and_fence`, `trailing_comma`, `prose_wrapper`, `broken_json`) while semantic faults (`wrong_arg_type`, `missing_field`, `unknown_tool`) are caught and repaired by `repair.py`. **Not real local-LLM performance.**

| Mode | Structured | Repair | Pass Rate | Passed/Total | Repaired Steps | Avg Retries | Avg Latency (ms) | Total Tokens |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `off` | `off` | off | 25.0% | 3/12 | 0 | 0.00 | 0.1 | 16990 |
| `repair` | `json` | on | 100.0% | 12/12 | 8 | 0.42 | 0.2 | 46218 |
| `schema_repair` | `auto` | on | 100.0% | 12/12 | 4 | 0.33 | 0.2 | 44961 |

*(Token counts above are mock character-length estimates. On `missing_file_recovery`, step 1 hits the expected missing-file `tool_error`, so it is logged as `tool_error` rather than `repaired`.)*

### Benchmark Your Own Local Model

```bash
uv run harness bench --base-url http://localhost:1234/v1 --model <model-name> --save-md
```

Paste your live output table here (do not mix with mock numbers):

| Model | Server | Mode | Pass Rate | Passed/Total | Repaired Steps | Avg Retries | Avg Latency (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| *(fill in)* | *(LM Studio / Ollama)* | `off` / `repair` / `schema_repair` | — | — | — | — | — |

## Testing & Security

```bash
uv run pytest -v
```

- **Path jail:** rejects `../`, absolute/rooted paths, null bytes, and escaping symlinks.
- **`SubprocessSandbox`:** `python -I`, stripped minimal env, bounded pipe reading, wall-clock timeout with process-group kill, Linux-guarded `RLIMIT_CPU` / `RLIMIT_AS`.
- **`DockerSandbox`:** non-root `sandbox` user, `--network=none`, `--memory=256m`, `--cpus=1`, `--pids-limit=64`, `--read-only`, `--tmpfs /tmp:size=64m`, `--security-opt=no-new-privileges`.
- **Viewer isolation:** `fastapi` / `uvicorn` are optional extras and never imported by core CLI commands; SQLite opens read-only; benchmark file listing restricts to `bench_*.json` inside the report directory.
