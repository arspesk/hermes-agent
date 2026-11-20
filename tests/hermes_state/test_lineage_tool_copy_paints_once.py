"""A tool result carried across a compression rotation paints once, as the parent's original (#135655).

Live receipt (2026-11-19): parent 20261119_145813_9df14c row 421055 (a 20,067-char ``skill_view`` result) and
child 20261119_182628_4a88e0 row 422481 (its 168-char ``[skill_view] … SKILL_PRUNED`` stub) share
``message_uid`` and timestamp and are both active. The single-session rule only pairs copies inside one
session, so the lineage read painted 20 such tool results twice, the stub at the seam under a later turn
(72 on the seven-session kanban lineage).
"""

import pytest

from hermes_state import SessionDB

PARENT, CHILD = "parent", "child"
FULL = "FULL " * 1000
STUB = "[read_file] pruned stub"


@pytest.fixture()
def db(tmp_path):
    instance = SessionDB(tmp_path / "state.db")
    yield instance
    instance.close()


def _seed(db: SessionDB) -> None:
    db.create_session(PARENT, source="cli")
    db.append_messages_batch(PARENT, [
        {"role": "user", "content": "read it", "timestamp": 100.0},
        {"role": "assistant", "content": "", "timestamp": 101.0,
         "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "content": FULL, "tool_call_id": "call-1", "tool_name": "read_file", "timestamp": 102.0},
        {"role": "assistant", "content": "done reading", "timestamp": 103.0},
    ])
    carried = [dict(m) for m in db.get_messages_as_conversation(PARENT) if m["role"] != "user"]
    next(m for m in carried if m["role"] == "tool")["content"] = STUB
    db.publish_compression_child(
        parent_session_id=PARENT, child_session_id=CHILD, source="cli",
        messages=[{"role": "user", "content": "[CONTEXT COMPACTION — REFERENCE ONLY]\nsummary",
                   "_compressed_summary": True}, *carried],
        require_compression_lease=False,
    )


def _tool_bodies(rows):
    return [m.get("content") for m in rows if m["role"] == "tool"]


def test_the_lineage_read_paints_the_parent_original_once(db):
    _seed(db)
    assert _tool_bodies(db.get_messages(CHILD)) == [STUB]  # the child really holds the stub copy

    for rows in (
        db.get_messages(CHILD, include_compacted=True, include_ancestors=True),
        db.get_messages(CHILD, include_compacted=True, include_ancestors=True, limit=2, latest=True)
        + db.get_messages(CHILD, include_compacted=True, include_ancestors=True, limit=50, offset=2, latest=True),
        db.get_messages_as_conversation(CHILD, include_ancestors=True, include_compacted=True),
        db.get_resume_conversations(CHILD)[1],
    ):
        assert _tool_bodies(rows) == [FULL]


def test_the_model_view_keeps_the_stub(db):
    _seed(db)

    model, _display = db.get_resume_conversations(CHILD)

    assert _tool_bodies(model) == [STUB]
