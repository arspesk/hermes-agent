"""Cross-board REFERENCE links (``task_refs``, ``link-ref`` / ``unlink-ref``).

A ref records "this card is related to that card on another board" for a human
or agent to follow. It is informational only: it never gates, blocks, orders or
promotes dispatch — ``task_links`` stays the sole dependency gate. These tests
pin the storage migration, validation-at-link-time, dangling rendering and the
read-only guarantee for other boards.

Every test runs against throwaway boards: ``HERMES_HOME`` and
``HERMES_KANBAN_HOME`` live under ``tmp_path``, so no live board DB can be
touched.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli import kanban as kb_cli
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli.kanban_parser import build_parser

ROOT = Path(__file__).resolve().parents[2]

_CLEAR_ENV = (
    "HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_TASK",
    "HERMES_DELEGATED_CHILD_CONTEXT",
)


def _isolate(tmp_path, monkeypatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    kanban_root = tmp_path / "kanban-root"
    kanban_root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(kanban_root))
    for var in _CLEAR_ENV:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb._INITIALIZED_PATHS.clear()
    return kanban_root


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)
    kb.init_db()
    return tmp_path / "kanban-root"


@pytest.fixture
def bare_home(tmp_path, monkeypatch):
    """A home with no initialized DB (the migration test builds a legacy one)."""
    _isolate(tmp_path, monkeypatch)
    return tmp_path / "kanban-root"


def _run_cli(capsys, *argv: str) -> tuple[int, str, str]:
    """Drive the real ``hermes kanban`` argparse tree in-process."""
    parser = argparse.ArgumentParser(prog="hermes", add_help=False)
    sub = parser.add_subparsers(dest="command")
    build_parser(sub)
    args = parser.parse_args(["kanban", *argv])
    rc = kb_cli.kanban_command(args)
    captured = capsys.readouterr()
    return rc, captured.out, captured.err


def _task(conn, title: str) -> str:
    return kb.create_task(conn, title=title, assignee="alice")


def _dir_snapshot(path: Path):
    return sorted(
        (entry.name, entry.stat().st_size, entry.stat().st_mtime_ns)
        for entry in path.iterdir()
    )


# ---------------------------------------------------------------------------
# 1. Additive migration on an existing (pre-patch) board DB
# ---------------------------------------------------------------------------

def test_existing_db_gains_task_refs_without_touching_tasks(bare_home):
    path = kb.kanban_db_path(board="default")
    legacy = re.sub(
        r"CREATE TABLE IF NOT EXISTS task_refs \(.*?\n\);\n", "", kb.SCHEMA_SQL, flags=re.DOTALL)
    legacy = re.sub(
        r"CREATE INDEX IF NOT EXISTS idx_task_refs_target[^\n]*\n", "", legacy)
    assert "CREATE TABLE IF NOT EXISTS task_refs" not in legacy
    assert "idx_task_refs_target" not in legacy

    raw = sqlite3.connect(path)
    raw.executescript(legacy)
    raw.execute(
        "INSERT INTO tasks (id, title, status, created_at, created_by) VALUES (?, ?, ?, ?, ?)",
        ("t_aaa00001", "legacy one", "ready", 1700000000, "old"),
    )
    raw.execute(
        "INSERT INTO tasks (id, title, status, created_at, created_by) VALUES (?, ?, ?, ?, ?)",
        ("t_aaa00002", "legacy two", "todo", 1700000100, "old"),
    )
    raw.commit()
    project = "SELECT id, title, body, assignee, status, created_at, created_by FROM tasks ORDER BY id"
    before_rows = [tuple(r) for r in raw.execute(project)]
    raw.close()

    kb.init_db(board="default")
    kb.create_board("dev")
    with kbc.connect_closing(board="dev") as dev_conn:
        dev_task = _task(dev_conn, "legacy target")

    with kbc.connect_closing(board="default") as conn:
        assert conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'task_refs'"
        ).fetchone()
        after_rows = [tuple(r) for r in conn.execute(project)]
        assert after_rows == before_rows
        assert len(after_rows) == 2
        assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 2

        row = kb.create_task_ref(
            conn, "t_aaa00001", "dev", dev_task, note="legacy link", created_by="alice")
        assert row["note"] == "legacy link"
        refs = kb.list_task_refs(conn, "t_aaa00001")
        assert [(r["ref_board"], r["ref_task_id"]) for r in refs] == [("dev", dev_task)]
        assert refs[0]["exists"] is True


# ---------------------------------------------------------------------------
# 2. create / list / delete roundtrip on one board
# ---------------------------------------------------------------------------

def test_create_list_delete_roundtrip(kanban_home):
    kb.create_board("dev")
    with kbc.connect_closing() as conn:
        source = _task(conn, "source")
    with kbc.connect_closing(board="dev") as dev_conn:
        target = _task(dev_conn, "target")

    with kbc.connect_closing() as conn:
        created = kb.create_task_ref(
            conn, source, "dev", target, note="see the other card", created_by="alice")
        assert created["task_id"] == source
        assert created["ref_board"] == "dev"
        assert created["ref_task_id"] == target
        assert created["note"] == "see the other card"
        assert created["created_by"] == "alice"
        assert created["created_at"] > 0

        refs = kb.list_task_refs(conn, source)
        assert len(refs) == 1
        assert refs[0]["note"] == "see the other card"
        assert refs[0]["created_by"] == "alice"
        assert refs[0]["exists"] is True

        with pytest.raises(ValueError, match="already references"):
            kb.create_task_ref(conn, source, "dev", target)

        assert kb.delete_task_ref(conn, source, "dev", target) is True
        assert kb.delete_task_ref(conn, source, "dev", target) is False
        assert kb.list_task_refs(conn, source) == []


# ---------------------------------------------------------------------------
# 3. Validation (DB layer + CLI exit codes)
# ---------------------------------------------------------------------------

def test_validation_errors_at_db_layer(kanban_home):
    kb.create_board("dev")
    with kbc.connect_closing() as conn:
        source = _task(conn, "source")
        target = _task(conn, "target")
        with pytest.raises(ValueError, match="unknown board"):
            kb.create_task_ref(conn, source, "nope", target)
        with pytest.raises(ValueError, match="unknown task"):
            kb.create_task_ref(conn, source, "dev", "t_deadbeef")
        with pytest.raises(ValueError, match="unknown task"):
            kb.create_task_ref(conn, "t_deadbeef", "default", target)
        with pytest.raises(ValueError, match="cannot reference itself"):
            kb.create_task_ref(conn, source, "default", source)
        with pytest.raises(ValueError, match="references are cross-board"):
            kb.create_task_ref(conn, source, "default", target)


def test_cli_usage_and_validation_exit_codes(kanban_home, capsys):
    kb.create_board("dev")
    with kbc.connect_closing() as conn:
        source = _task(conn, "source")
        target = _task(conn, "target")
    with kbc.connect_closing(board="dev") as conn:
        dev_task = _task(conn, "dev task")

    for bad in (f"{source} nocolon", f"{source} :t_x", f"{source} dev:"):
        rc, out, err = _run_cli(capsys, "link-ref", *bad.split(" ", 1))
        assert rc == 2, (bad, rc, out, err)
        assert "<board>:<task_id>" in err

    cases = [
        (f"nope:{target}", "unknown board"),
        ("dev:t_deadbeef", "unknown task"),
        (f"default:{source}", "cannot reference itself"),
        (f"default:{target}", "references are cross-board"),
    ]
    for spec, message in cases:
        rc, out, err = _run_cli(capsys, "link-ref", source, spec)
        assert rc == 2, (spec, rc, out, err)
        assert message in err

    rc, out, err = _run_cli(capsys, "link-ref", source, f"dev:{dev_task}", "--json")
    assert rc == 0, (rc, out, err)
    created = json.loads(out)
    assert created["ref_board"] == "dev" and created["ref_task_id"] == dev_task

    rc, out, err = _run_cli(capsys, "link-ref", source, f"dev:{dev_task}")
    assert rc == 2 and "already references" in err

    # The failed calls wrote nothing extra.
    with kbc.connect_closing() as conn:
        assert len(kb.list_task_refs(conn, source)) == 1


# ---------------------------------------------------------------------------
# 4. Incoming discovery across boards (+ a board with no task_refs table)
# ---------------------------------------------------------------------------

def test_incoming_refs_across_boards_and_old_board_tolerated(kanban_home):
    kb.create_board("alpha")
    kb.create_board("charlie")
    kb.create_board("old")

    with kbc.connect_closing(board="alpha") as conn:
        x_id = _task(conn, "alpha X")
    with kbc.connect_closing(board="charlie") as conn:
        y_id = _task(conn, "charlie Y")

    with kbc.connect_closing(board="alpha") as conn:
        kb.create_task_ref(conn, x_id, "charlie", y_id, note="cross", created_by="alice")

    # A pre-patch board: the table simply is not there.
    with kbc.connect_closing(board="old") as conn:
        conn.execute("DROP TABLE task_refs")
        conn.commit()

    with kbc.connect_closing(board="alpha") as conn:
        outgoing = kb.list_task_refs(conn, x_id)
        assert [r["ref_board"] for r in outgoing] == ["charlie"]
        assert outgoing[0]["exists"] is True
        incoming = kb.find_incoming_task_refs(conn, x_id, board="alpha")
        assert incoming == []

    # Opening Y on its own board discovers the ref left by alpha; the alphabetic
    # scan also walks the ``old`` board without a task_refs table and skips it.
    with kbc.connect_closing(board="charlie") as conn:
        incoming = kb.find_incoming_task_refs(conn, y_id, board="charlie")
        assert len(incoming) == 1
        assert incoming[0]["board"] == "alpha"
        assert incoming[0]["task_id"] == x_id
        assert incoming[0]["note"] == "cross"
        assert incoming[0]["exists"] is True
        assert kb.list_task_refs(conn, y_id) == []


# ---------------------------------------------------------------------------
# 5. Dangling target renders ``(missing)`` and never raises
# ---------------------------------------------------------------------------

def test_dangling_target_renders_missing(kanban_home, capsys):
    kb.create_board("dev")
    with kbc.connect_closing() as conn:
        source = _task(conn, "source")
    with kbc.connect_closing(board="dev") as conn:
        target = _task(conn, "gone soon")
    with kbc.connect_closing() as conn:
        kb.create_task_ref(conn, source, "dev", target, note="temporary", created_by="alice")
    with kbc.connect_closing(board="dev") as conn:
        kb.create_task_ref(conn, target, "default", source, note="target's own")

    with kbc.connect_closing(board="dev") as conn:
        assert kb.delete_task(conn, target) is True
        # The deleted task's own outgoing refs go with it; the ref pointing AT
        # it survives on the other board and renders ``(missing)``.
        assert conn.execute(
            "SELECT COUNT(*) FROM task_refs WHERE task_id = ?", (target,)).fetchone()[0] == 0

    rc, out, err = _run_cli(capsys, "show", source)
    assert rc == 0, (out, err)
    assert "(missing)" in out
    assert "Cross-board refs:" in out

    rc, out, err = _run_cli(capsys, "show", source, "--json")
    assert rc == 0
    refs = json.loads(out)["refs"]
    assert refs["outgoing"][0]["exists"] is False
    assert refs["incoming"] == []

    with kbc.connect_closing() as conn:
        ctx = kb.build_worker_context(conn, source)
    assert "(missing)" in ctx


# ---------------------------------------------------------------------------
# 6. The incoming scan is read-only and never creates files
# ---------------------------------------------------------------------------

def test_incoming_scan_does_not_touch_the_other_board(kanban_home, monkeypatch):
    kb.create_board("alpha")
    kb.create_board("charlie")
    with kbc.connect_closing(board="alpha") as conn:
        x_id = _task(conn, "alpha X")
    with kbc.connect_closing(board="charlie") as conn:
        y_id = _task(conn, "charlie Y")
    with kbc.connect_closing(board="alpha") as conn:
        kb.create_task_ref(conn, x_id, "charlie", y_id, created_by="alice")
        # Every live board is WAL. In WAL mode a plain read-write open that only
        # SELECTs still creates -wal/-shm and drops them again on clean close,
        # so the snapshot alone cannot tell RW from RO; the explicit write probe
        # below is what pins it (the mode must still be WAL for that open to be
        # observable in the directory at all).
        assert conn.execute("PRAGMA journal_mode=WAL").fetchone()[0].lower() == "wal"

    alpha_dir = kb.board_dir("alpha")
    assert not (alpha_dir / "kanban.db-wal").exists()
    assert not (alpha_dir / "kanban.db-shm").exists()
    before = _dir_snapshot(alpha_dir)

    opened: list[str] = []
    real_open = kb._open_board_db_readonly

    @contextlib.contextmanager
    def probe_read_only(board):
        with real_open(board) as other:
            if other is not None:
                opened.append(board)
                with pytest.raises(sqlite3.OperationalError, match="readonly"):
                    other.execute("CREATE TABLE _scan_write_probe (x INTEGER)")
            yield other

    monkeypatch.setattr(kb, "_open_board_db_readonly", probe_read_only)
    with kbc.connect_closing(board="charlie") as conn:
        incoming = kb.find_incoming_task_refs(conn, y_id, board="charlie")
    after = _dir_snapshot(alpha_dir)

    assert "alpha" in opened
    assert [r["board"] for r in incoming] == ["alpha"]
    assert after == before
    assert not (alpha_dir / "kanban.db-wal").exists()
    assert not (alpha_dir / "kanban.db-shm").exists()


# ---------------------------------------------------------------------------
# 7. CLI smoke through the real parser
# ---------------------------------------------------------------------------

def test_cli_link_show_unlink_smoke(kanban_home, capsys):
    kb.create_board("dev")
    with kbc.connect_closing() as conn:
        source = _task(conn, "source")
    with kbc.connect_closing(board="dev") as conn:
        target = _task(conn, "dev task")

    rc, out, err = _run_cli(
        capsys, "link-ref", source, f"dev:{target}", "--note", "hello", "--json")
    assert rc == 0, (out, err)
    created = json.loads(out)
    assert created["note"] == "hello"

    rc, out, err = _run_cli(capsys, "show", source, "--json")
    assert rc == 0
    payload = json.loads(out)
    assert payload["refs"]["outgoing"][0]["ref_board"] == "dev"
    assert payload["refs"]["incoming"] == []

    rc, out, err = _run_cli(capsys, "--board", "dev", "show", target, "--json")
    assert rc == 0
    payload = json.loads(out)
    assert payload["refs"]["incoming"][0]["board"] == "default"
    assert payload["refs"]["incoming"][0]["task_id"] == source

    rc, out, err = _run_cli(capsys, "unlink-ref", source, f"dev:{target}", "--json")
    assert rc == 0 and json.loads(out) == {"deleted": True}

    with kbc.connect_closing() as conn:
        assert kb.list_task_refs(conn, source) == []

    rc, out, err = _run_cli(capsys, "link-ref", source, "nocolon")
    assert rc == 2 and "<board>:<task_id>" in err


# ---------------------------------------------------------------------------
# 8. A dispatched worker (env-pinned) still renders the real cross-board trail
# ---------------------------------------------------------------------------

def _two_board_graph(*, mutual: bool = False) -> tuple[str, str]:
    """default:S -> dev:T, optionally with dev:T -> default:S as well."""
    kb.create_board("dev")
    with kbc.connect_closing() as conn:
        source = _task(conn, "default source")
    with kbc.connect_closing(board="dev") as conn:
        target = _task(conn, "dev target")
    with kbc.connect_closing() as conn:
        kb.create_task_ref(conn, source, "dev", target, note="see dev", created_by="alice")
    if mutual:
        with kbc.connect_closing(board="dev") as conn:
            kb.create_task_ref(conn, target, "default", source, note="see default", created_by="bob")
    return source, target


def _pin_worker(monkeypatch, board: str, task_id: str) -> None:
    """What the dispatcher injects: a task id, a board name and the DB pin."""
    monkeypatch.setenv("HERMES_KANBAN_TASK", task_id)
    monkeypatch.setenv("HERMES_KANBAN_BOARD", board)
    monkeypatch.setenv("HERMES_KANBAN_DB", str(kb._board_db_path_unpinned(board)))


def test_pinned_worker_renders_valid_outgoing_ref(kanban_home, monkeypatch):
    source, _target = _two_board_graph()
    _pin_worker(monkeypatch, "default", source)

    with kbc.connect_closing(board="default") as conn:
        bundle = kb.task_refs_bundle(conn, source)
        rendered = kb.render_task_refs(
            bundle["outgoing"], bundle["incoming"], unavailable=bundle["unavailable"])

    assert bundle["outgoing"][0]["exists"] is True
    assert bundle["unavailable"] == []
    text = "\n".join(rendered)
    assert "(missing)" not in text
    assert "(not checked)" not in text


def test_pinned_worker_reports_own_slug_and_sees_incoming(kanban_home, monkeypatch):
    source, target = _two_board_graph()
    _pin_worker(monkeypatch, "dev", target)

    with kbc.connect_closing(board="dev") as conn:
        # The DB pin maps every slug to this file; the slug must still be dev.
        assert kb._board_slug_for_conn(conn) == "dev"
        bundle = kb.task_refs_bundle(conn, target)

    assert bundle["unavailable"] == []
    assert len(bundle["incoming"]) == 1
    assert bundle["incoming"][0]["task_id"] == source
    assert bundle["incoming"][0]["board"] == "default"


def test_pinned_worker_tool_surface_carries_refs(kanban_home, monkeypatch):
    source, _target = _two_board_graph(mutual=True)
    _pin_worker(monkeypatch, "default", source)

    from tools import kanban_tools as kt
    payload = json.loads(kt._handle_show({"task_id": source}))

    assert "error" not in payload, payload
    assert payload["refs"]["outgoing"][0]["exists"] is True
    assert payload["refs"]["incoming"], payload["refs"]


def test_pinned_worker_context_includes_refs(kanban_home, monkeypatch):
    source, _target = _two_board_graph(mutual=True)
    _pin_worker(monkeypatch, "default", source)

    with kbc.connect_closing(board="default") as conn:
        ctx = kb.build_worker_context(conn, source)

    assert "## Cross-board refs" in ctx
    assert "dev:" in ctx
    assert "(missing)" not in ctx


def test_delegated_child_does_not_open_sibling_board(kanban_home, monkeypatch):
    source, target = _two_board_graph()
    dev_dir = kb.board_dir("dev")
    before = _dir_snapshot(dev_dir)

    _pin_worker(monkeypatch, "default", source)
    monkeypatch.setenv("HERMES_DELEGATED_CHILD_CONTEXT", "1")

    with kbc.connect_closing(board="default") as conn:
        bundle = kb.task_refs_bundle(conn, source)
        rendered = kb.render_task_refs(
            bundle["outgoing"], bundle["incoming"], unavailable=bundle["unavailable"])

    assert bundle["outgoing"][0]["exists"] is None
    assert bundle["unavailable"] == ["dev"]
    text = "\n".join(rendered)
    assert "(not checked)" in text
    # Fenced: the sibling's directory was never touched or created.
    assert _dir_snapshot(dev_dir) == before
    assert "dev:" + target in text


def _run_cli_subprocess(kanban_home: Path, *args: str, **env_extra: str):
    """Real ``hermes kanban`` child with an explicit env dict."""
    env = dict(os.environ)
    env["HERMES_HOME"] = str(kanban_home / ".hermes")
    env["HERMES_KANBAN_HOME"] = str(kanban_home)
    env["HERMES_DISABLE_LAZY_INSTALLS"] = "1"
    env["PYTHONPATH"] = str(ROOT)
    env.pop("HERMES_DELEGATED_CHILD_CONTEXT", None)
    env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-m", "hermes_cli.main", "kanban", *args],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
        timeout=120, check=False,
    )


def test_cli_show_under_worker_pins_smoke(kanban_home, monkeypatch):
    source, _target = _two_board_graph()
    (kanban_home / ".hermes").mkdir(exist_ok=True)

    proc = _run_cli_subprocess(
        kanban_home, "show", source,
        HERMES_KANBAN_DB=str(kb._board_db_path_unpinned("default")),
        HERMES_KANBAN_TASK=source,
        HERMES_KANBAN_BOARD="default",
    )
    assert proc.returncode == 0, (proc.returncode, proc.stdout, proc.stderr)
    assert "(missing)" not in proc.stdout
    assert "Cross-board refs:" in proc.stdout


# ---------------------------------------------------------------------------
# 9. One unreadable sibling board never breaks show/show --json/the tool/context
# ---------------------------------------------------------------------------

def _lock_db(path: Path, mode: int) -> None:
    path.chmod(mode)


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read a chmod 000 file")
def test_unreadable_sibling_board_is_unavailable_not_an_error(kanban_home, capsys):
    kb.create_board("locked")
    with kbc.connect_closing() as conn:
        source = _task(conn, "unrelated source")
    with kbc.connect_closing(board="locked") as conn:
        locked_task = _task(conn, "on the locked board")
    with kbc.connect_closing(board="locked") as conn:
        kb.create_task_ref(conn, locked_task, "default", source, note="incoming from locked")

    locked_db = kb.board_dir("locked") / "kanban.db"
    try:
        _lock_db(locked_db, 0o000)

        proc = _run_cli_subprocess(kanban_home, "show", source)
        assert proc.returncode == 0, (proc.returncode, proc.stdout, proc.stderr)
        assert "cannot read board(s) locked" in proc.stdout

        proc = _run_cli_subprocess(kanban_home, "show", source, "--json")
        assert proc.returncode == 0, (proc.returncode, proc.stdout, proc.stderr)
        payload = json.loads(proc.stdout)
        assert payload["refs"]["unavailable"] == ["locked"]

        from tools import kanban_tools as kt
        tool_payload = json.loads(kt._handle_show({"task_id": source}))
        assert "error" not in tool_payload, tool_payload
        assert tool_payload["refs"]["unavailable"] == ["locked"]

        with kbc.connect_closing() as conn:
            ctx = kb.build_worker_context(conn, source)
        assert "unrelated source" in ctx

        with kbc.connect_closing() as conn:
            with pytest.raises(ValueError, match="unavailable"):
                kb.create_task_ref(conn, source, "locked", locked_task)

        rc, out, err = _run_cli(capsys, "link-ref", source, f"locked:{locked_task}")
        assert rc == 2, (rc, out, err)
        assert "locked" in err and "unavailable" in err
    finally:
        _lock_db(locked_db, 0o600)


# ---------------------------------------------------------------------------
# 10. A corrupt / non-SQLite sibling DB is "unavailable", never "(missing)"
# ---------------------------------------------------------------------------

def _corrupt_db_file(path: Path) -> None:
    """Replace a board DB with bytes SQLite cannot open as a database.

    Half-copied / overwritten files are the real-world shape: the path exists,
    ``sqlite3.connect`` on it succeeds, and the failure only surfaces on the
    first query. Stale WAL sidecars are removed so the file itself is the only
    thing read.
    """
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = Path(str(path) + suffix)
        if sidecar.exists():
            sidecar.unlink()
    path.write_bytes(b"this is not a sqlite database\n" * 64)


def test_corrupt_sibling_board_is_unavailable_not_missing(kanban_home, capsys):
    kb.create_board("corrupt")
    with kbc.connect_closing() as conn:
        source = _task(conn, "source on default")
    with kbc.connect_closing(board="corrupt") as conn:
        target = _task(conn, "target on the corrupt board")
    with kbc.connect_closing() as conn:
        kb.create_task_ref(conn, source, "corrupt", target, note="see corrupt")
        # Baseline: readable sibling resolves normally, so the assertions
        # below can only be satisfied by the corruption itself.
        bundle = kb.task_refs_bundle(conn, source)
    assert bundle["outgoing"][0]["exists"] is True
    assert bundle["unavailable"] == []

    _corrupt_db_file(kb.board_dir("corrupt") / "kanban.db")

    with kbc.connect_closing() as conn:
        bundle = kb.task_refs_bundle(conn, source)
        rendered = kb.render_task_refs(
            bundle["outgoing"], bundle["incoming"], unavailable=bundle["unavailable"])
        # The open helper itself must refuse the file: connect() alone accepts it.
        with kb._open_board_db_readonly("corrupt") as opened:
            assert opened is None
        # Reading the sibling must not raise, and must not claim the task is gone.
        assert kb._ref_target_exists(conn, "default", "corrupt", target) is None
        with pytest.raises(ValueError, match="unavailable"):
            kb.create_task_ref(conn, source, "corrupt", target)

    assert bundle["outgoing"][0]["exists"] is None
    assert bundle["unavailable"] == ["corrupt"]
    text = "\n".join(rendered)
    assert "(not checked)" in text
    assert "(missing)" not in text
    assert "cannot read board(s) corrupt" in text

    rc, out, err = _run_cli(capsys, "link-ref", source, f"corrupt:{target}")
    assert rc == 2, (rc, out, err)
    assert "corrupt" in err and "unavailable" in err
