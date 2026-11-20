"""A resume snapshot paints a message carried across a compression rotation once.

Live receipt (2026-11-19, 20261119_212018_5e1bb7): the lineage tool fold keeps a carried tool result as the
parent's original, so the display set held the original (archived) while the child's live copy stayed in the
live set. ``_merge_live_in_stored_order`` emitted both, and an attach snapshot painted 40 tool results twice,
the user's four clarify answers among them. The live rows must stay complete (CLI history, /undo, rewind).
"""

from types import SimpleNamespace

from gateway.config import Platform
from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_contract import SessionRef
from gateway.session_local_recovery import local_history
from hermes_state import SessionDB
from hermes_state_runtime import begin_runtime_epoch

FULL = '{"responses": [{"question": "Q1", "user_response": "yes"}]} ' * 50
STUB = "[clarify output demoted at compaction]"


def _seed(db: SessionDB) -> None:
    db.create_session("root", source="telegram", session_key="agent:telegram:dm:1")
    db.append_messages_batch("root", [
        {"role": "user", "content": "ask me", "timestamp": 100.0},
        {"role": "assistant", "content": "", "timestamp": 101.0,
         "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "clarify", "arguments": "{}"}}]},
        {"role": "tool", "content": FULL, "tool_call_id": "call-1", "tool_name": "clarify", "timestamp": 102.0},
        {"role": "assistant", "content": "answers saved", "timestamp": 103.0},
    ])
    carried = [dict(m) for m in db.get_messages_as_conversation("root") if m["role"] != "user"]
    next(m for m in carried if m["role"] == "tool")["content"] = STUB
    assert db.try_acquire_compression_lock("root", "holder")
    db.publish_compression_child(
        parent_session_id="root", child_session_id="child", source="telegram",
        messages=[{"role": "user", "content": "[CONTEXT COMPACTION — REFERENCE ONLY]\nsummary",
                   "_compressed_summary": True}, *carried],
        compression_lock_holder="holder")
    db.append_message("child", "user", "next question")


def _history(tmp_path, db):
    authority = SessionAuthority(SimpleNamespace(_draining=False, config=SimpleNamespace(multiplex_profiles=False)),
                                 profile_id="owned", instance_id="current", db=db,
                                 epoch=begin_runtime_epoch(db, instance_id="current"))
    authority.sessions["root"] = LiveSession(SimpleNamespace(platform=Platform.TELEGRAM, user_id="human"),
                                             "agent:telegram:dm:1")
    return local_history(authority, SessionRef("owned", "root"))


def test_a_carried_tool_result_paints_once_in_the_snapshot(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    with SessionDB(db_path=tmp_path / "state.db") as db:
        _seed(db)
        history = _history(tmp_path, db)

        tools = [m for m in history if m["role"] == "tool"]
        assert len(tools) == 1
        assert not tools[0].get("archived")
        uids = [m["message_uid"] for m in history if m.get("message_uid")]
        assert len(uids) == len(set(uids))


def test_the_live_rows_stay_the_stored_transcript(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    with SessionDB(db_path=tmp_path / "state.db") as db:
        _seed(db)
        history = _history(tmp_path, db)

        assert [m["row_id"] for m in history if not m.get("archived")] == [m["id"] for m in db.get_messages("child")]
        # The root's own prompt is not carried, so it still shows, archived.
        assert [m["content"] for m in history if m.get("archived")] == ["ask me"]
