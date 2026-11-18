"""Regressions for ``kanban_db.reopen_task`` — the done-recovery verb (#99577).

Before this, a task stuck in ``done`` (a reviewer rejection that never got
recorded, or a forged ``UPDATE ... SET status='done'``) had no CLI path out:
``reopen-review`` / ``unblock`` / ``promote`` all refuse because the task is
not in their source lane, so operators reached for raw ``sqlite3``. These tests
pin the recovery contract:

* a ``done`` task reopens to its parent-gated landing status with an audited
  ``reopened`` event carrying the required reason + actor,
* the reason is mandatory (no silent/accidental reopen),
* only ``done`` tasks are eligible,
* ``assignee`` is left exactly as-is — a done reopen never restores a previous
  assignee (gh-sync assigns explicitly after reopening, so an implicit restore
  would silently overwrite it),
* descendants dispatched on the retracted result are re-gated (shared
  ``invalidate_descendants_for_parent_reopen`` semantics),
* a run left open under the forged completion (the issue's stale dead-PID
  ``running`` run) is reclaimed, restoring the runs invariant,
* ``dry_run`` validates without mutating, and the CLI surfaces the same
  contract (``--ids`` bulk, ``--json``, required ``--reason``).

Every test runs against a throwaway board: ``HERMES_HOME`` and
``HERMES_KANBAN_HOME`` both point inside ``tmp_path``, so no live board DB can
be touched.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from hermes_cli import kanban as kb_cli
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli.kanban_parser import build_parser


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolate the board: HERMES_HOME and HERMES_KANBAN_HOME both live in tmp_path."""
    home = tmp_path / ".hermes"
    home.mkdir()
    kanban_root = tmp_path / "kanban-root"
    kanban_root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(kanban_root))
    for var in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_TASK"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    assert Path(db_path).is_relative_to(tmp_path)
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    return kanban_root


@pytest.fixture
def conn(kanban_home):
    with kbc.connect() as c:
        yield c


def _done_task(conn, **kw) -> str:
    tid = kb.create_task(conn, title=kw.pop("title", "t"), assignee="builder", **kw)
    assert kb.complete_task(conn, tid, result="implemented")
    return tid


def _reopened_event(conn, task_id: str):
    for ev in kb.list_events(conn, task_id):
        if ev.kind == "reopened":
            return ev
    return None


def test_reopen_done_moves_to_ready_and_writes_audited_event(conn):
    tid = _done_task(conn)
    assert kb.get_task(conn, tid).status == "done"

    ok, err = kb.reopen_task(conn, tid, actor="alice", reason="reviewer rejected")
    assert ok is True and err is None

    task = kb.get_task(conn, tid)
    assert task.status == "ready"          # no parents -> ready
    assert task.completed_at is None        # no longer complete
    assert task.current_run_id is None

    ev = _reopened_event(conn, tid)
    assert ev is not None, "a 'reopened' event must be recorded"
    assert ev.payload["reason"] == "reviewer rejected"
    assert ev.payload["actor"] == "alice"
    assert ev.payload["from_status"] == "done"
    assert ev.payload["status"] == "ready"


def test_reopen_requires_a_reason(conn):
    tid = _done_task(conn)
    ok, err = kb.reopen_task(conn, tid, actor="alice", reason="   ")
    assert ok is False
    assert err and "reason" in err
    # State untouched — the guard is the whole point (#99577).
    assert kb.get_task(conn, tid).status == "done"
    assert _reopened_event(conn, tid) is None


def test_reopen_refuses_a_non_done_task(conn):
    tid = kb.create_task(conn, title="t", assignee="builder")  # 'ready', not done
    ok, err = kb.reopen_task(conn, tid, actor="alice", reason="oops")
    assert ok is False
    assert err and "done" in err
    assert kb.get_task(conn, tid).status == "ready"


def test_reopen_refuses_unknown_task(conn):
    ok, err = kb.reopen_task(conn, "t_missing", actor="alice", reason="x")
    assert ok is False
    assert err and "not found" in err


def test_reopen_dry_run_does_not_mutate(conn):
    tid = _done_task(conn)
    ok, err = kb.reopen_task(conn, tid, actor="alice", reason="peek", dry_run=True)
    assert ok is True and err is None
    assert kb.get_task(conn, tid).status == "done"
    assert _reopened_event(conn, tid) is None


def test_reopen_keeps_the_current_assignee_and_never_restores_a_previous_one(conn):
    """gh-sync contract: reopen leaves ``assignee`` alone; the caller assigns after.

    ``reopen_review_task`` restores the implementer from the ``review_requested``
    event. ``reopen_task`` must NOT do that: an external assigner (gh-sync)
    reopens and then assigns explicitly, so a restore-here would race it and
    silently move the card back to a stale profile.

    The fixture has to *earn* the discriminating power, or the test is vacuous:
    it runs a real review cycle, so a ``review_requested`` event carrying
    ``implementer`` provenance exists for a restore to feed on (that is exactly
    what gh-sync's PR cards produce — they are reviewed before they are done).
    Only then is the card forged into ``done`` with a different assignee, the way
    an out-of-band assigner would land it. A reopen that restored the recorded
    implementer would overwrite ``gallery-owner`` with ``builder`` here.
    """
    tid = kb.create_task(conn, title="pr card", assignee="builder")
    assert kb.request_review(conn, tid, summary="PR ready", reviewer="reviewer")
    events = kb.list_events(conn, tid)
    review_ev = next((e for e in events if e.kind == "review_requested"), None)
    assert review_ev is not None, "fixture must produce review provenance"
    assert review_ev.payload["implementer"] == "builder", (
        "the pre-review implementer is what a mistaken restore would resurrect"
    )

    with kb.write_txn(conn):
        conn.execute(
            "UPDATE tasks SET status = 'done', assignee = 'gallery-owner' WHERE id = ?",
            (tid,),
        )
    assert kb.get_task(conn, tid).status == "done"
    assert kb.get_task(conn, tid).assignee == "gallery-owner"

    ok, err = kb.reopen_task(conn, tid, actor="gh-sync", reason="issue reopened upstream")
    assert ok is True and err is None

    task = kb.get_task(conn, tid)
    assert task.status == "ready"
    assert task.assignee == "gallery-owner", (
        "reopen must not restore the pre-done assignee; gh-sync assigns afterwards"
    )
    assert task.assignee != "builder", (
        "reopen resurrected the implementer recorded on review_requested — "
        "that is reopen_review_task's contract, not reopen_task's"
    )


def test_reopen_invalidates_done_descendants(conn):
    parent = _done_task(conn, title="parent")
    child = kb.create_task(conn, title="child", assignee="builder", parents=[parent])
    assert kb.complete_task(conn, child, result="built on parent")
    assert kb.get_task(conn, child).status == "done"

    ok, err = kb.reopen_task(conn, parent, actor="alice", reason="redo parent")
    assert ok is True and err is None

    # The child was built on the parent's now-retracted result -> re-gated.
    child_task = kb.get_task(conn, child)
    assert child_task.status == "todo"
    assert child_task.completed_at is None


def test_reopen_lands_in_todo_while_a_parent_is_still_open(conn):
    """Parent-gated landing: a forged 'done' under an open parent reopens to todo.

    ``complete_task`` refuses a task whose parent is unfinished (and completing
    the parent would then re-gate this one), so the done row is written directly
    — the same forged-completion shape the verb exists to repair.
    """
    parent = kb.create_task(conn, title="parent", assignee="builder")
    tid = kb.create_task(conn, title="child", assignee="builder", parents=[parent])
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status = 'done' WHERE id = ?", (tid,))
    assert kb.get_task(conn, tid).status == "done"

    ok, err = kb.reopen_task(conn, tid, actor="alice", reason="parent still open")
    assert ok is True and err is None
    assert kb.get_task(conn, tid).status == "todo"


def test_reopen_reclaims_a_run_left_open_by_a_forged_completion(conn):
    # Simulate the issue's forged completion: a running claim raw-UPDATEd to
    # 'done' without closing the run, leaving a dangling running run + claim.
    tid = kb.create_task(conn, title="t", assignee="builder")
    claimed = kb.claim_task(conn, tid)
    assert claimed is not None and kb.get_task(conn, tid).status == "running"
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status = 'done' WHERE id = ?", (tid,))

    # Precondition: the run is still open under the forged 'done'.
    open_before = conn.execute(
        "SELECT COUNT(*) FROM task_runs WHERE task_id = ? AND ended_at IS NULL",
        (tid,),
    ).fetchone()[0]
    assert open_before == 1

    ok, err = kb.reopen_task(conn, tid, actor="alice", reason="dead worker")
    assert ok is True and err is None

    task = kb.get_task(conn, tid)
    assert task.status in {"ready", "todo"}
    assert task.current_run_id is None
    assert task.claim_lock is None
    # The dangling run is closed — no run left running/open for this task.
    open_after = conn.execute(
        "SELECT COUNT(*) FROM task_runs WHERE task_id = ? AND ended_at IS NULL",
        (tid,),
    ).fetchone()[0]
    assert open_after == 0


# ---------------------------------------------------------------------------
# CLI surface: `hermes kanban reopen <id> [--ids …] --reason … [--dry-run] [--json]`
# ---------------------------------------------------------------------------


def _reopen_ns(task_id, *, ids=None, reason="recovery", dry_run=False, as_json=False):
    return argparse.Namespace(
        task_id=task_id,
        ids=list(ids or []) or None,
        reason=reason,
        dry_run=dry_run,
        json=as_json,
    )


def test_cli_reopen_bulk_ids_reopens_all(kanban_home, capsys):
    with kbc.connect() as conn:
        ids = [_done_task(conn, title=f"t{i}") for i in range(3)]
    rc = kb_cli._cmd_reopen(_reopen_ns(ids[0], ids=ids[1:]))
    assert rc == 0
    out = capsys.readouterr().out
    for tid in ids:
        assert f"Reopened {tid}" in out
    with kbc.connect() as conn:
        for tid in ids:
            assert kb.get_task(conn, tid).status == "ready"
            assert _reopened_event(conn, tid) is not None


def test_cli_reopen_non_done_task_fails_loudly(kanban_home, capsys):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="t", assignee="builder")
    rc = kb_cli._cmd_reopen(_reopen_ns(tid))
    assert rc == 1
    err = capsys.readouterr().err
    assert f"cannot reopen {tid}" in err and "done" in err


def test_cli_reopen_dry_run_json_reports_without_mutating(kanban_home, capsys):
    with kbc.connect() as conn:
        tid = _done_task(conn)
    rc = kb_cli._cmd_reopen(_reopen_ns(tid, reason="peek", dry_run=True, as_json=True))
    assert rc == 0
    payload = capsys.readouterr().out
    assert '"reopened": true' in payload
    assert '"dry_run": true' in payload
    with kbc.connect() as conn:
        assert kb.get_task(conn, tid).status == "done"


def test_parser_reopen_requires_a_reason():
    parser = argparse.ArgumentParser()
    kanban_parser = build_parser(parser.add_subparsers(dest="kanban_action"))

    args = kanban_parser.parse_args(["reopen", "t_x", "--reason", "stuck card"])
    assert args.reason == "stuck card"
    assert args.dry_run is False and args.json is False and args.ids is None

    with pytest.raises(SystemExit):
        kanban_parser.parse_args(["reopen", "t_x"])
