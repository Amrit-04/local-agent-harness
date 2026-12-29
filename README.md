# local-agent-harness

A lightweight, zero-bloat local multi-agent sandbox and tool-call harness in Python — **no LangChain, LlamaIndex, CrewAI, or heavy frameworks**.

## Why This Exists

Small local/open-weight LLMs (4B–14B via LM Studio, Ollama, or vLLM) frequently fail in agent loops for predictable reasons:

- Wrapping JSON in `<think>...</think>` reasoning blocks, markdown code fences, or prose
- Emitting trailing commas, truncated JSON, or missing required fields
- Passing wrong argument types (e.g. `"200"` for `int`), hallucinated extra keys, or unknown tool names
- Running unsafe code without timeouts, output caps, or workspace path jails
- Lacking reproducible, non-LLM-judged benchmarks to verify reliability

`local-agent-harness` wraps any OpenAI-compatible endpoint with strict Pydantic validation, multi-stage JSON extraction + feedback-driven self-repair, isolated subprocess/Docker code execution, jailed filesystem tools, SQLite telemetry, optional role-scoped multi-agent delegation, and a deterministic 12-task benchmark suite.

## Architecture

```text
                       +---------------------------+
                       |         cli.py            |
                       | run | trace | runs | bench|
                       +-------------+-------------+
                                     |
                                     v
+----------------+     +---------------------------+     +------------------+
|  harness/llm   |<--->|   harness/orchestrator    |---->|  harness/tracer  |
| OpenAICompat   |     |  Step Loop + Few-Shot     |     | SQLite (runs &   |
| MockLLMClient  |     |  Multi-Agent Delegation   |     | steps telemetry) |
+----------------+     +------+-------------+------+     +------------------+
                              |             |
                              v             v
                    +-----------------+  +--------------------+
                    | harness/repair  |  |   harness/tools    |
                    | <think> strip   |  | @register_tool     |
                    | fence unwrap    |  | strict Pydantic    |
                    | balanced { ... }|  | workspace path jail|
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

Requires **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
```

### Run Offline (No GPU / No Server)

```bash
uv run harness run "Inspect the workspace" --mock
```

### Run with LM Studio

Start LM Studio's local server (default `http://localhost:1234/v1`), load a model, then run:

```bash
uv run harness run "Summarize sales.csv and save a report to summary.txt" \
  --base-url http://localhost:1234/v1 \
  --model <your-loaded-model-id> \
  --workspace ./my-workspace
```

### Run with Ollama

Start Ollama (`ollama serve`), pull a model (e.g. `ollama pull qwen2.5-coder:7b`), then run:

```bash
uv run harness run "Fix the bug in app.py and verify with tests" \
  --base-url http://localhost:11434/v1 \
  --model qwen2.5-coder:7b \
  --workspace ./my-workspace
```

### Multi-Agent Mode

Enable the Coordinator's `delegate_task(role, instruction)` tool with role-scoped permissions (`researcher` and `verifier` are read-only; `coder` can write and execute Python):

```bash
uv run harness run "Fix pricing.py and have verifier confirm the result" \
  --base-url http://localhost:11434/v1 \
  --model qwen2.5-coder:7b \
  --multi-agent \
  --workspace ./my-workspace
```

## Docker Sandbox (Optional Hardening)

Build the minimal non-root sandbox image:

```bash
docker build -f Dockerfile.sandbox -t local-agent-harness-sandbox:latest .
```

Run any command with Docker execution (`--network=none`, `--memory=256m`, `--cpus=1`, `--pids-limit=64`, `--read-only`, `--tmpfs /tmp:size=64m`, `--security-opt=no-new-privileges`):

```bash
uv run harness run "Compute summary stats from data.csv" \
  --sandbox docker \
  --base-url http://localhost:1234/v1 \
  --model <your-model> \
  --workspace ./my-workspace
```

## CLI Reference

| Command | Description |
| --- | --- |
| `harness run "<task>"` | Run a task (`--base-url`, `--model`, `--api-key`, `--sandbox`, `--workspace`, `--max-steps`, `--max-retries`, `--timeout`, `--no-repair`, `--multi-agent`, `--mock`, `--db`) |
| `harness trace <run_id>` | Show a Rich timeline table of every step (role, tool, retries, tokens, latency, status, detail) |
| `harness runs` | List recent runs from SQLite (`--limit`, `--db`) |
| `harness bench` | Run the 12-task benchmark comparing repair-on vs. repair-off (`--mock`, `--base-url`, `--model`, `--sandbox`, `--db`) |

Traces and benchmark JSON reports are written to `.harness_traces/` by default (configurable via `--db` or `HARNESS_TRACES_DB`).

## Reproducible Benchmarks

The suite in `benchmarks/tasks.yaml` contains **12 deterministic tasks** across CSV aggregation, Python bug fixing, log regex extraction, summary statistics, multi-step file pipelines, missing-file error recovery, and code generation — all verified **programmatically** (no LLM-as-judge).

### Mock Self-Repair Regression Check (Offline)

> **Important:** The table below is the actual output of `uv run harness bench --mock` run during development. It uses `MockLLMClient` with intentionally injected faults (`<think>` + code fences, trailing commas, prose wrappers, wrong arg types, missing fields, unknown tool names, broken JSON) to verify the self-repair and sandboxing pipeline. **It is NOT real local-LLM performance.**

```text
 Benchmark Summary — MOCK SELF-REPAIR REGRESSION CHECK (not
                    real LLM performance)
┌─────────────────────────┬────────────────┬────────────────┐
│ Metric                  │    With Repair │ Without Repair │
├─────────────────────────┼────────────────┼────────────────┤
│ Tasks Passed            │ 12/12 (100.0%) │   3/12 (25.0%) │
│ Repair Recovery Rate    │         100.0% │           0.0% │
│ Repaired Steps          │              8 │              0 │
│ Failed Steps            │              0 │              9 │
│ Avg Retries / Task      │           0.42 │           0.00 │
│ Avg Latency / Task (ms) │            0.1 │            0.1 │
│ Total Tokens            │          45936 │          16877 │
└─────────────────────────┴────────────────┴────────────────┘
```

*(On `missing_file_recovery`, step 1 auto-repairs `<think>` + code fence and then hits an expected `FileNotFoundError` on `primary.txt`, so it is logged as `tool_error` rather than `repaired` — resulting in 8 `repaired` steps instead of 9. Token counts above are mock character-length estimates, not tokenizer counts.)*

### Measure Your Own Local Model

Run the exact same 12-task benchmark against your local server:

```bash
uv run harness bench --base-url http://localhost:11434/v1 --model qwen2.5-coder:7b
```

Record your real results here:

| Model | Server | With Repair Pass Rate | Without Repair Pass Rate | Repair Recovery Rate | Avg Retries / Task | Avg Latency / Task (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| *(fill in)* | *(LM Studio / Ollama)* | — | — | — | — | — |

## Running Tests

```bash
uv run pytest -v
```

Covers JSON extraction and strict schema validation (`tests/test_repair.py`), workspace path jail / truncation / subprocess timeout / stripped env / Docker hardening flags (`tests/test_sandbox_and_tools.py`), orchestrator repair recovery / `OpenAICompatClient` fallback / multi-agent permissions / SQLite tracing (`tests/test_orchestrator_and_tracer.py`), and the 12-task mock benchmark (`tests/test_benchmarks.py`).

## Security Notes

- Filesystem tools (`read_file`, `write_file`, `list_dir`, `search_text`) reject absolute paths, `../` escapes, null bytes, and escaping symlinks.
- `SubprocessSandbox` executes `python -I -c <code>` with a stripped minimal environment, wall-clock timeout with process-group termination, bounded pipe reading, and Linux soft `RLIMIT_CPU` / `RLIMIT_AS` limits (gracefully skipped on Windows/non-Linux).
- `DockerSandbox` runs as non-root user `sandbox` inside a read-only container with no network and strict CPU/memory/PID caps.
- Note: `SubprocessSandbox` is intended for local development and trusted-ish experimentation; use `--sandbox docker` for stronger isolation of untrusted code.
