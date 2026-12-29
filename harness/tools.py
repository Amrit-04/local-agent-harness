"""Tool registry, @register_tool decorator, JSON schema generator, and built-in jailed tools."""

from __future__ import annotations

import inspect
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, get_type_hints

from pydantic import BaseModel, ConfigDict, Field, create_model

from harness.sandbox import SandboxExecutor, truncate_text
from harness.schemas import ToolExecutionResult

MAX_SEARCH_FILE_BYTES = 1_000_000  # 1 MB


class PathJailError(ValueError):
    """Raised when a filesystem tool attempts to escape the configured workspace directory."""


def resolve_safe_path(workspace_dir: Path, raw_path: str) -> Path:
    """Resolve ``raw_path`` strictly inside ``workspace_dir``, rejecting escapes & bad symlinks."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise PathJailError("Path must be a non-empty relative string.")
    if "\x00" in raw_path:
        raise PathJailError("Path must not contain null bytes.")

    root = workspace_dir.resolve()
    rel = Path(raw_path)

    # Reject absolute or rooted paths outright (POSIX '/...', Windows 'C:\...', '\...', UNC '\\...').
    if (
        rel.is_absolute()
        or bool(rel.root)
        or raw_path.startswith(("/", "\\"))
        or (len(raw_path) >= 2 and raw_path[1] == ":" and raw_path[0].isalpha())
    ):
        raise PathJailError(
            f"Absolute paths are forbidden inside the workspace jail: '{raw_path}'."
        )

    candidate = root / rel
    try:
        resolved = candidate.resolve(strict=False)
    except OSError as exc:
        raise PathJailError(f"Invalid path '{raw_path}': {exc}") from exc

    if not resolved.is_relative_to(root):
        raise PathJailError(
            f"Path traversal blocked: '{raw_path}' resolves outside workspace '{root}'."
        )

    # Guard against any existing symlink component along the path pointing outside root.
    current = root
    for part in rel.parts:
        if part in ("", "."):
            continue
        current = current / part
        if os.path.islink(current):
            target = current.resolve(strict=False)
            if not target.is_relative_to(root):
                raise PathJailError(
                    f"Symlink escape blocked: '{raw_path}' links outside workspace '{root}'."
                )

    return resolved


def _build_args_model(func: Callable[..., Any], tool_name: str) -> type[BaseModel]:
    """Generate a strict Pydantic model from a tool function's signature and type hints."""
    sig = inspect.signature(func)
    try:
        hints = get_type_hints(func)
    except Exception:
        hints = {}

    fields: dict[str, Any] = {}
    for param_name, param in sig.parameters.items():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        annotation = hints.get(param_name, Any)
        if param.default is inspect.Parameter.empty:
            fields[param_name] = (annotation, Field(...))
        else:
            fields[param_name] = (annotation, Field(default=param.default))

    model_name = f"{''.join(part.capitalize() for part in tool_name.split('_'))}Args"
    return create_model(
        model_name,
        __config__=ConfigDict(strict=True, extra="forbid"),
        **fields,
    )


def _extract_description(func: Callable[..., Any], explicit: str | None) -> str:
    if explicit:
        return explicit.strip()
    doc = inspect.getdoc(func)
    if doc:
        return doc.splitlines()[0].strip()
    return f"Execute {func.__name__}."


@dataclass
class ToolSpec:
    """Registered tool metadata, executable callable, and generated schemas."""

    name: str
    description: str
    func: Callable[..., Any]
    args_model: type[BaseModel]
    json_schema: dict[str, Any]
    read_only: bool = False


class ToolRegistry:
    """Container for registered tools with schema export, subsetting, and safe execution."""

    def __init__(self, *, max_output_chars: int = 4000) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self.max_output_chars = max_output_chars

    def register(
        self,
        func: Callable[..., Any] | None = None,
        *,
        name: str | None = None,
        description: str | None = None,
        read_only: bool = False,
    ) -> Callable[..., Any]:
        """Register a Python function as a harness tool."""

        def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            tool_name = name or fn.__name__
            args_model = _build_args_model(fn, tool_name)
            schema = args_model.model_json_schema()
            schema.pop("title", None)
            spec = ToolSpec(
                name=tool_name,
                description=_extract_description(fn, description),
                func=fn,
                args_model=args_model,
                json_schema=schema,
                read_only=read_only,
            )
            self._tools[tool_name] = spec
            return fn

        if func is not None:
            return _decorator(func)
        return _decorator

    def add_spec(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def has_tool(self, name: str) -> bool:
        return name in self._tools

    def get(self, name: str) -> ToolSpec:
        if name not in self._tools:
            raise KeyError(f"Unknown tool: '{name}'")
        return self._tools[name]

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def specs(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def subset(self, allowed_names: list[str] | set[str]) -> ToolRegistry:
        """Return a new registry containing only the specified tool names."""
        allowed = set(allowed_names)
        sub = ToolRegistry(max_output_chars=self.max_output_chars)
        for name, spec in self._tools.items():
            if name in allowed:
                sub.add_spec(spec)
        return sub

    def prompt_schemas(self) -> list[dict[str, Any]]:
        """Return JSON-serializable tool descriptions for the system prompt."""
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "read_only": spec.read_only,
                "parameters": spec.json_schema,
            }
            for spec in self._tools.values()
        ]

    def execute(
        self,
        name: str,
        args: dict[str, Any],
        *,
        max_output_chars: int | None = None,
    ) -> ToolExecutionResult:
        """Validate args and execute a tool, catching errors and truncating output."""
        limit = self.max_output_chars if max_output_chars is None else max_output_chars
        start = time.perf_counter()
        if name not in self._tools:
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                error=f"Unknown tool '{name}'.",
                duration_ms=(time.perf_counter() - start) * 1000,
            )

        spec = self._tools[name]
        try:
            validated = spec.args_model.model_validate(args)
            raw_result = spec.func(**validated.model_dump())
            duration_ms = (time.perf_counter() - start) * 1000

            if isinstance(raw_result, ToolExecutionResult):
                out_text, out_trunc = truncate_text(raw_result.output, limit)
                err_text = raw_result.error
                err_trunc = False
                if err_text:
                    err_text, err_trunc = truncate_text(err_text, limit)
                return ToolExecutionResult(
                    tool_name=name,
                    ok=raw_result.ok,
                    output=out_text,
                    error=err_text,
                    duration_ms=raw_result.duration_ms or duration_ms,
                    truncated=raw_result.truncated or out_trunc or err_trunc,
                )

            text = str(raw_result)
            out_text, truncated = truncate_text(text, limit)
            return ToolExecutionResult(
                tool_name=name,
                ok=True,
                output=out_text,
                duration_ms=duration_ms,
                truncated=truncated,
            )
        except PathJailError as exc:
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                error=str(exc),
                duration_ms=(time.perf_counter() - start) * 1000,
            )
        except Exception as exc:
            err_text, err_trunc = truncate_text(f"{type(exc).__name__}: {exc}", limit)
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                error=err_text,
                duration_ms=(time.perf_counter() - start) * 1000,
                truncated=err_trunc,
            )


def register_tool(
    registry: ToolRegistry,
    *,
    name: str | None = None,
    description: str | None = None,
    read_only: bool = False,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator registering a function on the provided ``ToolRegistry``."""
    return registry.register(name=name, description=description, read_only=read_only)


def _is_binary_bytes(sample: bytes) -> bool:
    return b"\x00" in sample


def build_default_registry(
    workspace_dir: Path,
    sandbox: SandboxExecutor,
    *,
    timeout_s: float = 15.0,
    max_output_chars: int = 4000,
) -> ToolRegistry:
    """Create a ToolRegistry populated with the 5 sandboxed built-in tools."""
    registry = ToolRegistry(max_output_chars=max_output_chars)
    ws_root = workspace_dir.resolve()
    ws_root.mkdir(parents=True, exist_ok=True)

    @register_tool(registry, read_only=False)
    def run_python(code: str) -> ToolExecutionResult:
        """Execute a Python snippet inside the isolated sandbox and return stdout/stderr."""
        res = sandbox.execute(
            code,
            ws_root,
            timeout_s=timeout_s,
            max_output_chars=max_output_chars,
        )
        parts: list[str] = []
        if res.stdout:
            parts.append(res.stdout.rstrip("\n"))
        if res.stderr and not res.ok:
            # Error field carries stderr detail; include concise stdout separately.
            pass
        elif res.stderr:
            parts.append(f"[stderr]\n{res.stderr.rstrip()}")
        output = "\n".join(parts)
        return ToolExecutionResult(
            tool_name="run_python",
            ok=res.ok,
            output=output,
            error=res.error,
            duration_ms=res.duration_ms,
            truncated=res.truncated,
        )

    @register_tool(registry, read_only=True)
    def read_file(path: str, max_lines: int = 200) -> str:
        """Read a UTF-8 text file inside the workspace (relative path, capped at max_lines)."""
        if max_lines < 1:
            raise ValueError("max_lines must be >= 1.")
        target = resolve_safe_path(ws_root, path)
        if not target.exists():
            raise FileNotFoundError(f"File not found: '{path}'.")
        if not target.is_file():
            raise IsADirectoryError(f"Path is not a regular file: '{path}'.")
        raw = target.read_bytes()
        if _is_binary_bytes(raw[:4096]):
            raise ValueError(f"Refusing to read binary file: '{path}'.")
        lines = raw.decode("utf-8", errors="replace").splitlines()
        if len(lines) > max_lines:
            omitted = len(lines) - max_lines
            return "\n".join(lines[:max_lines]) + f"\n[TRUNCATED: {omitted} lines omitted]"
        return "\n".join(lines)

    @register_tool(registry, read_only=False)
    def write_file(path: str, content: str) -> str:
        """Write UTF-8 text to a file inside the workspace, creating parent dirs if needed."""
        target = resolve_safe_path(ws_root, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Re-check containment after creating parent directories.
        if not target.resolve(strict=False).is_relative_to(ws_root):
            raise PathJailError(f"Write target escaped workspace jail: '{path}'.")
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} chars to '{path}'."

    @register_tool(registry, read_only=True)
    def list_dir(path: str = ".") -> str:
        """List files and directories inside a relative directory within the workspace."""
        target = resolve_safe_path(ws_root, path)
        if not target.exists():
            raise FileNotFoundError(f"Directory not found: '{path}'.")
        if not target.is_dir():
            raise NotADirectoryError(f"Path is not a directory: '{path}'.")
        entries: list[str] = []
        for item in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            suffix = "/" if item.is_dir() else ""
            entries.append(f"{item.name}{suffix}")
        return "\n".join(entries) if entries else "(empty directory)"

    @register_tool(registry, read_only=True)
    def search_text(pattern: str, path: str = ".") -> str:
        """Search files in the workspace for a regex pattern (falls back to literal substring)."""
        target = resolve_safe_path(ws_root, path)
        if not target.exists():
            raise FileNotFoundError(f"Path not found: '{path}'.")
        try:
            compiled = re.compile(pattern)
        except re.error:
            compiled = re.compile(re.escape(pattern))

        files = [target] if target.is_file() else sorted(target.rglob("*"))
        matches: list[str] = []
        max_matches = 100
        for file_path in files:
            if not file_path.is_file():
                continue
            if os.path.islink(file_path):
                if not file_path.resolve(strict=False).is_relative_to(ws_root):
                    continue
            try:
                if file_path.stat().st_size > MAX_SEARCH_FILE_BYTES:
                    continue
                sample = file_path.read_bytes()
            except OSError:
                continue
            if _is_binary_bytes(sample[:4096]):
                continue
            rel_name = file_path.resolve(strict=False).relative_to(ws_root).as_posix()
            for lineno, line in enumerate(
                sample.decode("utf-8", errors="replace").splitlines(), start=1
            ):
                if compiled.search(line):
                    matches.append(f"{rel_name}:{lineno}: {line}")
                    if len(matches) >= max_matches:
                        matches.append(f"[TRUNCATED: stopped after {max_matches} matches]")
                        return "\n".join(matches)
        return "\n".join(matches) if matches else "(no matches)"

    return registry
