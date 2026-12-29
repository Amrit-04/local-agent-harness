"""Execution sandboxes (Subprocess and Docker) with cross-platform resource limits."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from pydantic import BaseModel

try:
    import resource  # Linux / POSIX only
except ImportError:
    resource = None  # type: ignore[assignment]

DEFAULT_DOCKER_IMAGE = "local-agent-harness-sandbox:latest"
TRUNCATION_MARKER = "\n[TRUNCATED: {omitted} chars omitted]"


def truncate_text(text: str, max_chars: int) -> tuple[str, bool]:
    """Truncate text to at most ``max_chars`` characters with an explicit marker."""
    if len(text) <= max_chars:
        return text, False
    omitted = len(text) - max_chars
    return text[:max_chars] + TRUNCATION_MARKER.format(omitted=omitted), True


class SandboxResult(BaseModel):
    """Outcome of running code inside a sandbox backend."""

    ok: bool
    stdout: str = ""
    stderr: str = ""
    exit_code: int | None = None
    duration_ms: float = 0.0
    truncated: bool = False
    timed_out: bool = False
    error: str | None = None


class SandboxExecutor(ABC):
    """Abstract interface for isolated code execution backends."""

    mode: str = "abstract"

    @abstractmethod
    def execute(
        self,
        code: str,
        workspace_dir: Path,
        *,
        timeout_s: float = 15.0,
        max_output_chars: int = 4000,
    ) -> SandboxResult:
        """Execute a Python snippet inside ``workspace_dir`` with limits."""


def build_minimal_env() -> dict[str, str]:
    """Return a stripped minimal environment with no inherited secrets or API keys."""
    env: dict[str, str] = {
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUNBUFFERED": "1",
    }
    # Windows Python requires SystemRoot to initialize Winsock / Crypto / encodings cleanly.
    if os.name == "nt":
        for key in ("SystemRoot", "SYSTEMROOT"):
            val = os.environ.get(key)
            if val:
                env[key] = val
                break
        comspec = os.environ.get("COMSPEC")
        if comspec:
            env["COMSPEC"] = comspec
    return env


def _drain_stream(stream: Any, max_chars: int, out_bucket: dict[str, Any]) -> None:
    """Read text from a pipe up to a bounded character buffer while draining excess."""
    cap = max(max_chars, 256)
    chunks: list[str] = []
    kept = 0
    total = 0
    try:
        while True:
            data = stream.read(4096)
            if not data:
                break
            total += len(data)
            if kept < cap:
                remaining = cap - kept
                chunks.append(data[:remaining])
                kept += min(len(data), remaining)
    except Exception:
        pass
    finally:
        try:
            stream.close()
        except Exception:
            pass
    out_bucket["text"] = "".join(chunks)
    out_bucket["total"] = total


def _make_posix_preexec(cpu_seconds: int, memory_mb: int) -> Any:
    """Create a preexec_fn applying Linux/POSIX soft resource limits when available."""

    def _apply_limits() -> None:
        if resource is None or not sys.platform.startswith("linux"):
            return
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
        except (ValueError, OSError):
            pass
        try:
            mem_bytes = memory_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        except (ValueError, OSError):
            pass

    return _apply_limits


def _kill_process_tree(proc: subprocess.Popen[str]) -> None:
    """Terminate a subprocess and its process group on POSIX (or kill fallback on Windows)."""
    if os.name == "posix":
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            return
        except (ProcessLookupError, PermissionError, OSError):
            pass
    try:
        proc.kill()
    except (ProcessLookupError, PermissionError, OSError):
        pass


class SubprocessSandbox(SandboxExecutor):
    """Default isolated subprocess sandbox running ``python -I -c <code>``."""

    mode = "subprocess"

    def __init__(self, *, memory_limit_mb: int = 512) -> None:
        self.memory_limit_mb = memory_limit_mb

    def execute(
        self,
        code: str,
        workspace_dir: Path,
        *,
        timeout_s: float = 15.0,
        max_output_chars: int = 4000,
    ) -> SandboxResult:
        start = time.perf_counter()
        resolved_ws = workspace_dir.resolve()
        resolved_ws.mkdir(parents=True, exist_ok=True)

        cmd = [sys.executable, "-I", "-c", code]
        env = build_minimal_env()

        popen_kwargs: dict[str, Any] = {
            "cwd": str(resolved_ws),
            "env": env,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "stdin": subprocess.DEVNULL,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
        }
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True
            cpu_limit = max(1, int(timeout_s) + 2)
            popen_kwargs["preexec_fn"] = _make_posix_preexec(
                cpu_seconds=cpu_limit,
                memory_mb=self.memory_limit_mb,
            )

        try:
            proc = subprocess.Popen(cmd, **popen_kwargs)
        except OSError as exc:
            return SandboxResult(
                ok=False,
                error=f"Failed to start sandbox subprocess: {exc}",
                duration_ms=(time.perf_counter() - start) * 1000,
            )

        stdout_bucket: dict[str, Any] = {"text": "", "total": 0}
        stderr_bucket: dict[str, Any] = {"text": "", "total": 0}
        t_out = threading.Thread(
            target=_drain_stream, args=(proc.stdout, max_output_chars, stdout_bucket), daemon=True
        )
        t_err = threading.Thread(
            target=_drain_stream, args=(proc.stderr, max_output_chars, stderr_bucket), daemon=True
        )
        t_out.start()
        t_err.start()

        timed_out = False
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_process_tree(proc)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass

        t_out.join(timeout=2)
        t_err.join(timeout=2)

        raw_out = stdout_bucket["text"]
        raw_err = stderr_bucket["text"]
        truncated = False
        if stdout_bucket["total"] > len(raw_out):
            raw_out += TRUNCATION_MARKER.format(omitted=stdout_bucket["total"] - len(raw_out))
            truncated = True
        if stderr_bucket["total"] > len(raw_err):
            raw_err += TRUNCATION_MARKER.format(omitted=stderr_bucket["total"] - len(raw_err))
            truncated = True

        duration_ms = (time.perf_counter() - start) * 1000
        if timed_out:
            return SandboxResult(
                ok=False,
                stdout=raw_out,
                stderr=raw_err,
                exit_code=proc.returncode,
                duration_ms=duration_ms,
                truncated=truncated,
                timed_out=True,
                error=f"Execution timed out after {timeout_s:.1f}s and was terminated.",
            )

        ok = proc.returncode == 0
        error_msg = None if ok else (raw_err.strip() or f"Process exited with code {proc.returncode}.")
        return SandboxResult(
            ok=ok,
            stdout=raw_out,
            stderr=raw_err,
            exit_code=proc.returncode,
            duration_ms=duration_ms,
            truncated=truncated,
            error=error_msg,
        )


def build_docker_cmd(
    code: str,
    workspace_dir: Path,
    *,
    image: str = DEFAULT_DOCKER_IMAGE,
    memory: str = "256m",
    cpus: str = "1",
    pids_limit: int = 64,
    tmpfs_size: str = "64m",
    container_name: str | None = None,
) -> list[str]:
    """Build the hardened ``docker run`` command list for executing Python code."""
    resolved_ws = str(workspace_dir.resolve())
    cmd = [
        "docker",
        "run",
        "--rm",
        "--network=none",
        f"--memory={memory}",
        f"--cpus={cpus}",
        f"--pids-limit={pids_limit}",
        "--read-only",
        "--tmpfs",
        f"/tmp:size={tmpfs_size}",
        "--security-opt=no-new-privileges",
    ]
    if container_name:
        cmd.extend(["--name", container_name])
    cmd.extend(
        [
            "-v",
            f"{resolved_ws}:/workspace:rw",
            "-w",
            "/workspace",
            image,
            "python",
            "-I",
            "-c",
            code,
        ]
    )
    return cmd


class DockerSandbox(SandboxExecutor):
    """Hardened Docker container sandbox for executing untrusted Python code."""

    mode = "docker"

    def __init__(
        self,
        *,
        image: str = DEFAULT_DOCKER_IMAGE,
        memory: str = "256m",
        cpus: str = "1",
        pids_limit: int = 64,
        tmpfs_size: str = "64m",
    ) -> None:
        self.image = image
        self.memory = memory
        self.cpus = cpus
        self.pids_limit = pids_limit
        self.tmpfs_size = tmpfs_size

    def build_command(
        self, code: str, workspace_dir: Path, *, container_name: str | None = None
    ) -> list[str]:
        return build_docker_cmd(
            code,
            workspace_dir,
            image=self.image,
            memory=self.memory,
            cpus=self.cpus,
            pids_limit=self.pids_limit,
            tmpfs_size=self.tmpfs_size,
            container_name=container_name,
        )

    def execute(
        self,
        code: str,
        workspace_dir: Path,
        *,
        timeout_s: float = 15.0,
        max_output_chars: int = 4000,
    ) -> SandboxResult:
        start = time.perf_counter()
        workspace_dir.resolve().mkdir(parents=True, exist_ok=True)
        container_name = f"lah-sandbox-{uuid.uuid4().hex[:12]}"
        cmd = self.build_command(code, workspace_dir, container_name=container_name)

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                stdin=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except FileNotFoundError:
            return SandboxResult(
                ok=False,
                error=(
                    "Docker CLI not found. Install Docker or run with '--sandbox subprocess'."
                ),
                duration_ms=(time.perf_counter() - start) * 1000,
            )
        except OSError as exc:
            return SandboxResult(
                ok=False,
                error=f"Failed to launch Docker sandbox: {exc}",
                duration_ms=(time.perf_counter() - start) * 1000,
            )

        stdout_bucket: dict[str, Any] = {"text": "", "total": 0}
        stderr_bucket: dict[str, Any] = {"text": "", "total": 0}
        t_out = threading.Thread(
            target=_drain_stream, args=(proc.stdout, max_output_chars, stdout_bucket), daemon=True
        )
        t_err = threading.Thread(
            target=_drain_stream, args=(proc.stderr, max_output_chars, stderr_bucket), daemon=True
        )
        t_out.start()
        t_err.start()

        timed_out = False
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                subprocess.run(
                    ["docker", "kill", container_name],
                    capture_output=True,
                    timeout=5,
                )
            except Exception:
                pass
            _kill_process_tree(proc)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass

        t_out.join(timeout=2)
        t_err.join(timeout=2)

        raw_out = stdout_bucket["text"]
        raw_err = stderr_bucket["text"]
        truncated = False
        if stdout_bucket["total"] > len(raw_out):
            raw_out += TRUNCATION_MARKER.format(omitted=stdout_bucket["total"] - len(raw_out))
            truncated = True
        if stderr_bucket["total"] > len(raw_err):
            raw_err += TRUNCATION_MARKER.format(omitted=stderr_bucket["total"] - len(raw_err))
            truncated = True

        duration_ms = (time.perf_counter() - start) * 1000
        if timed_out:
            return SandboxResult(
                ok=False,
                stdout=raw_out,
                stderr=raw_err,
                exit_code=proc.returncode,
                duration_ms=duration_ms,
                truncated=truncated,
                timed_out=True,
                error=f"Docker execution timed out after {timeout_s:.1f}s; container killed.",
            )

        ok = proc.returncode == 0
        error_msg = None if ok else (raw_err.strip() or f"Docker exited with code {proc.returncode}.")
        return SandboxResult(
            ok=ok,
            stdout=raw_out,
            stderr=raw_err,
            exit_code=proc.returncode,
            duration_ms=duration_ms,
            truncated=truncated,
            error=error_msg,
        )


def make_sandbox(mode: str) -> SandboxExecutor:
    """Instantiate a sandbox executor by mode name."""
    if mode == "subprocess":
        return SubprocessSandbox()
    if mode == "docker":
        return DockerSandbox()
    raise ValueError(f"Unsupported sandbox mode '{mode}'. Choose 'subprocess' or 'docker'.")
