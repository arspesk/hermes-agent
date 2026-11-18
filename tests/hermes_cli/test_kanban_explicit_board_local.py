"""[clawbro-local 2026-10-22 explicit-board-create] With 2+ boards, creating a task must name its board.

A project card created without ``--board`` landed on ``default`` (t_f7b12e48). The CLI and the
``kanban_create`` tool now refuse that; one board, ``--board``, ``board=`` and the worker env pins still work.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_WORKTREE = Path(__file__).resolve().parents[2]


def _cli(args, home, extra=None):
    env = {k: v for k, v in os.environ.items()
           if k not in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_HOME",
                        "HERMES_DELEGATED_CHILD_CONTEXT", "HERMES_KANBAN_TASK")}
    env.update({"HERMES_HOME": str(home), "PYTHONPATH": str(_WORKTREE)}, **(extra or {}))
    return subprocess.run([sys.executable, "-m", "hermes_cli.main", "kanban"] + args, env=env,
                          capture_output=True, text=True, cwd=str(_WORKTREE), timeout=60, check=False)


def _titles(home, board):
    r = _cli(["--board", board, "list", "--json"], home)
    return [t["title"] for t in json.loads(r.stdout)]


def test_one_board_still_creates_without_board(tmp_path):
    r = _cli(["create", "solo", "--assignee", "dev"], tmp_path)
    assert r.returncode == 0, r.stderr
    assert _titles(tmp_path, "default") == ["solo"]


def test_several_boards_refuse_a_create_without_board(tmp_path):
    assert _cli(["boards", "create", "proj"], tmp_path).returncode == 0
    r = _cli(["create", "stray", "--assignee", "dev"], tmp_path)
    assert r.returncode == 2, (r.stdout, r.stderr)
    assert "pick a board" in r.stderr and "default, proj" in r.stderr, r.stderr
    assert _titles(tmp_path, "default") == [] and _titles(tmp_path, "proj") == []


def test_several_boards_accept_board_flag_including_default(tmp_path):
    assert _cli(["boards", "create", "proj"], tmp_path).returncode == 0
    assert _cli(["--board", "proj", "create", "p", "--assignee", "dev"], tmp_path).returncode == 0
    assert _cli(["--board", "default", "create", "d", "--assignee", "dev"], tmp_path).returncode == 0
    assert _titles(tmp_path, "proj") == ["p"] and _titles(tmp_path, "default") == ["d"]


def test_switched_current_board_alone_is_not_explicit(tmp_path):
    assert _cli(["boards", "create", "proj"], tmp_path).returncode == 0
    assert _cli(["boards", "switch", "proj"], tmp_path).returncode == 0
    assert _cli(["create", "x", "--assignee", "dev"], tmp_path).returncode == 2


def test_env_board_pin_counts_as_explicit(tmp_path):
    """Dispatcher workers carry HERMES_KANBAN_BOARD/DB; their fan-out must keep working."""
    assert _cli(["boards", "create", "proj"], tmp_path).returncode == 0
    r = _cli(["create", "w", "--assignee", "dev"], tmp_path, {"HERMES_KANBAN_BOARD": "proj"})
    assert r.returncode == 0, r.stderr
    assert _titles(tmp_path, "proj") == ["w"]


def test_archived_boards_do_not_count(tmp_path):
    assert _cli(["boards", "create", "old"], tmp_path).returncode == 0
    assert _cli(["boards", "rm", "old"], tmp_path).returncode == 0
    assert _cli(["create", "ok", "--assignee", "dev"], tmp_path).returncode == 0


@pytest.fixture
def two_boards(monkeypatch, tmp_path):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for v in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_HOME", "HERMES_KANBAN_TASK",
              "HERMES_DELEGATED_CHILD_CONTEXT"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_boards import create_board
    kb._INITIALIZED_PATHS.clear()
    create_board("proj")
    return home


def test_tool_refuses_without_board_and_accepts_with_it(two_boards):
    from tools import kanban_tools as kt
    out = json.loads(kt._handle_create({"title": "t", "assignee": "dev"}))
    assert "pick a board" in json.dumps(out), out
    ok = json.loads(kt._handle_create({"title": "t", "assignee": "dev", "board": "proj"}))
    assert ok.get("task_id") or ok.get("id"), ok
