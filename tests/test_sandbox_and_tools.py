"""Tests for workspace path jail, built-in tools, SubprocessSandbox, and DockerSandbox."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from harness.sandbox import (
    DEFAULT_DOCKER_IMAGE,
    DockerSandbox,
    SubprocessSandbox,
    build_docker_cmd,
    build_minimal_env,
)
from harness.tools import PathJailError, build_default_registry, resolve_safe_path


def test_path_jail_blocks_parent_traversal(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    with pytest.raises(PathJailError, match="traversal"):
        resolve_safe_path(ws, "../secret.txt")
    with pytest.raises(PathJailError, match="traversal"):
        resolve_safe_path(ws, "sub/../../secret.txt")


def test_path_jail_blocks_absolute_paths(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    for bad in ("/etc/passwd", "C:\\Windows\\System32\\cmd.exe", str(tmp_path / "outside.txt")):
        with pytest.raises(PathJailError, match="Absolute"):
            resolve_safe_path(ws, bad)


def test_path_jail_blocks_symlink_escape(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("top secret", encoding="utf-8")
    link = ws / "escape_link.txt"

    try:
        link.symlink_to(outside)
    except OSError:
        # Windows without symlink privileges: verify our symlink guard via mocking.
        real_resolve = Path.resolve

        def fake_resolve(self: Path, strict: bool = False) -> Path:
            if self.name == "escape_link.txt":
                return outside
            return real_resolve(self, strict=strict)

        with patch("os.path.islink", return_value=True), patch.object(
            Path, "resolve", fake_resolve
        ):
            with pytest.raises(PathJailError, match="traversal|Symlink"):
                resolve_safe_path(ws, "escape_link.txt")
        return

    with pytest.raises(PathJailError, match="traversal|Symlink"):
        resolve_safe_path(ws, "escape_link.txt")


def test_builtin_tools_crud_and_truncation(tmp_path: Path) -> None:
    sandbox = SubprocessSandbox()
    reg = build_default_registry(tmp_path, sandbox, timeout_s=5.0, max_output_chars=120)

    # write_file creates nested dirs inside jail
    w = reg.execute("write_file", {"path": "sub/hello.txt", "content": "alpha\nbeta\ngamma\n"})
    assert w.ok

    # read_file reads normally
    r = reg.execute("read_file", {"path": "sub/hello.txt", "max_lines": 10})
    assert r.ok
    assert "beta" in r.output

    # list_dir lists nested folder
    ld = reg.execute("list_dir", {"path": "."})
    assert ld.ok
    assert "sub/" in ld.output

    # search_text finds pattern
    sr = reg.execute("search_text", {"pattern": "bet.", "path": "."})
    assert sr.ok
    assert "sub/hello.txt:2: beta" in sr.output

    # write_file rejects traversal
    bad = reg.execute("write_file", {"path": "../escape.txt", "content": "nope"})
    assert not bad.ok
    assert "traversal" in (bad.error or "").lower()

    # Output truncation marker
    big = "A" * 500
    assert reg.execute("write_file", {"path": "big.txt", "content": big}).ok
    rbig = reg.execute("read_file", {"path": "big.txt", "max_lines": 10})
    assert rbig.ok
    assert rbig.truncated is True
    assert "[TRUNCATED:" in rbig.output


def test_subprocess_timeout_kills_infinite_loop(tmp_path: Path) -> None:
    sandbox = SubprocessSandbox()
    res = sandbox.execute("while True:\n    pass\n", tmp_path, timeout_s=0.6, max_output_chars=500)
    assert not res.ok
    assert res.timed_out is True
    assert "timed out" in (res.error or "").lower()


def test_subprocess_strips_environment_secrets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-super-secret-value")
    monkeypatch.setenv("MY_CUSTOM_TOKEN", "should-never-leak")

    env = build_minimal_env()
    assert "OPENAI_API_KEY" not in env
    assert "MY_CUSTOM_TOKEN" not in env

    sandbox = SubprocessSandbox()
    res = sandbox.execute(
        "import os; print(os.environ.get('OPENAI_API_KEY', 'MISSING'), os.environ.get('MY_CUSTOM_TOKEN', 'MISSING'))",
        tmp_path,
        timeout_s=5.0,
    )
    assert res.ok
    assert res.stdout.strip() == "MISSING MISSING"
    assert os.environ["OPENAI_API_KEY"] == "sk-super-secret-value"


def test_subprocess_handles_large_stdout_safely(tmp_path: Path) -> None:
    sandbox = SubprocessSandbox()
    res = sandbox.execute("print('x' * 50000)", tmp_path, timeout_s=5.0, max_output_chars=300)
    assert res.ok
    assert res.truncated is True
    assert "[TRUNCATED:" in res.stdout


def test_docker_cmd_contains_all_hardening_flags(tmp_path: Path) -> None:
    cmd = build_docker_cmd("print(1)", tmp_path, container_name="test-ctr")
    docker_obj = DockerSandbox()
    assert docker_obj.build_command("print(1)", tmp_path, container_name="test-ctr") == cmd

    for flag in (
        "--rm",
        "--network=none",
        "--memory=256m",
        "--cpus=1",
        "--pids-limit=64",
        "--read-only",
        "--tmpfs",
        "/tmp:size=64m",
        "--security-opt=no-new-privileges",
        "-v",
        f"{tmp_path.resolve()}:/workspace:rw",
        "-w",
        "/workspace",
        "--name",
        "test-ctr",
        DEFAULT_DOCKER_IMAGE,
        "python",
        "-I",
        "-c",
        "print(1)",
    ):
        assert flag in cmd, f"Missing docker hardening flag: {flag}"
