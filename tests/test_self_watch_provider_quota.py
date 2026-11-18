"""Regression tests for self-watch's standalone provider quota probe."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "skills/personal/self-watch/scripts/check_provider_quota.sh"
)


def _run_probe(tmp_path: Path, *, provider: str, key_var: str) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    if not SCRIPT.exists():
        pytest.skip(f"user-config script not present: {SCRIPT}")

    home = tmp_path / "hermes-home"
    python_bin = home / "hermes-agent/venv/bin/python"
    python_bin.parent.mkdir(parents=True)
    python_bin.write_text(
        f"#!/bin/sh\nexec {Path(sys.executable).as_posix()} \"$@\"\n",
        encoding="utf-8",
    )
    python_bin.chmod(0o755)
    (home / ".env").write_text(f"{key_var}=test-key\n", encoding="utf-8")
    (home / "config.yaml").write_text(
        "fallback_providers:\n"
        f"  - provider: {provider}\n"
        "    model: deepseek-v4.1-flash\n",
        encoding="utf-8",
    )

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    curl_log = tmp_path / "curl-args.txt"
    fake_curl = fake_bin / "curl"
    fake_curl.write_text(
        "#!/bin/sh\n"
        "printf '%s\\n' \"$@\" > \"$CURL_LOG\"\n"
        "printf '{\"choices\":[]}\\nHTTP_STATUS:200\\n'\n",
        encoding="utf-8",
    )
    fake_curl.chmod(0o755)

    env = os.environ.copy()
    env.pop("HERMES_CONFIG", None)
    env.update(
        {
            "HERMES_HOME": str(home),
            "PATH": f"{fake_bin}:{env['PATH']}",
            "CURL_LOG": str(curl_log),
        }
    )
    proc = subprocess.run(
        ["bash", str(SCRIPT)],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    args = curl_log.read_text(encoding="utf-8").splitlines() if curl_log.exists() else []
    return proc, args


def test_opencode_probe_sends_session_header(tmp_path: Path) -> None:
    """The raw curl probe must match Hermes's OpenCode routing contract."""
    proc, args = _run_probe(
        tmp_path,
        provider="opencode-go",
        key_var="OPENCODE_GO_API_KEY",
    )

    assert proc.returncode == 0, proc.stderr
    assert "x-opencode-session: self-watch-provider-probe" in args


def test_non_opencode_probe_still_runs_without_extra_headers(tmp_path: Path) -> None:
    """An empty provider-header set must not trip Bash's nounset mode."""
    proc, args = _run_probe(
        tmp_path,
        provider="commandcode",
        key_var="COMMANDCODE_API_KEY",
    )

    assert proc.returncode == 0, proc.stderr
    assert "OK: fallback[1] commandcode" in proc.stdout
    assert not any(arg.startswith("x-opencode-session:") for arg in args)
