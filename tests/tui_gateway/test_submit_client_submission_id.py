"""A Desktop on this backend sends its send id as ``client_submission_id``; the stored prompt carries it.

Live receipt (2026-11-19, the laptops' Desktops over SSH): every send first tried the canonical shape with
``submission_id``, this backend's contract refused it (4000), and the Desktop sent the prompt again without
it. Two requests per send, and the stored prompt had no ``display_metadata.submission_id``, so a laptop
window closed mid-send reopened with words that had already landed as a draft (the composer outbox reads
that id to tell), and a switch-back could not pair an unacknowledged prompt with its row.
"""

import types

from agent.turn_context import _stage_turn_user_message
from hermes_state import SessionDB
from run_agent import AIAgent
from tui_gateway import server


def _desktop_session(monkeypatch, db):
    monkeypatch.setattr(server, "_get_db", lambda: db)
    monkeypatch.setattr(server, "_schedule_agent_build", lambda _sid: None)
    monkeypatch.setattr(server, "_schedule_session_cap_enforcement", lambda: None)
    monkeypatch.setattr(server, "_register_session_cwd", lambda _session: None)
    resp = server.handle_request({"id": "c", "method": "session.create", "params": {"cols": 96, "source": "desktop"}})
    assert "result" in resp, resp
    return resp["result"]["session_id"], resp["result"]["stored_session_id"]


def _no_turn(monkeypatch, session):
    class InlineThread:
        def __init__(self, target, **kwargs):
            self.target = target

        def start(self):
            self.target()

    monkeypatch.setattr(server.threading, "Thread", InlineThread)
    monkeypatch.setattr(server, "_start_agent_build", lambda *args: None)
    monkeypatch.setattr(server, "_restart_completed_failed_agent_build", lambda *args: False)
    monkeypatch.setattr(server, "_run_after_agent_ready", lambda *args: session.pop("_submit_user_row", None))


def _submit(sid, text, **params):
    return server.handle_request({"id": "p", "method": "prompt.submit", "params": {
        "session_id": sid, "text": text, **params}})


def _user_rows(db, key):
    return [(m["content"], m.get("display_metadata")) for m in db.get_messages(key) if m["role"] == "user"]


def test_the_send_id_is_stored_on_the_prompt_and_the_receipt_stays_legacy(monkeypatch, tmp_path):
    db = SessionDB(db_path=tmp_path / "state.db")
    sid, key = _desktop_session(monkeypatch, db)
    session = server._sessions[sid]
    _no_turn(monkeypatch, session)
    try:
        stamped = _submit(sid, "please check the logs", client_submission_id="sub-1")["result"]
        session["running"] = False
        bare = _submit(sid, "and the config")["result"]

        assert _user_rows(db, key) == [
            ("please check the logs", {"submission_id": "sub-1"}), ("and the config", None)]
        # One request per send, and the Desktop reads it as the legacy receipt it always was.
        for receipt in (stamped, bare):
            assert receipt["status"] == "streaming"
            assert isinstance(receipt["user_row_id"], int)
            assert "submission_id" not in receipt and "admission_id" not in receipt
    finally:
        server._sessions.pop(sid, None)
        db.close()


def test_the_canonical_key_is_still_refused_so_an_older_desktop_falls_back_as_before(monkeypatch, tmp_path):
    db = SessionDB(db_path=tmp_path / "state.db")
    sid, key = _desktop_session(monkeypatch, db)
    session = server._sessions[sid]
    _no_turn(monkeypatch, session)
    try:
        refused = _submit(sid, "please check the logs", submission_id="sub-1")
        # The Desktop's pre-admission test: 4000 whose message names submission_id.
        assert refused["error"]["code"] == 4000
        assert "submission_id" in refused["error"]["message"]
        assert _user_rows(db, key) == []
    finally:
        server._sessions.pop(sid, None)
        db.close()


def _flush_agent(db, key):
    agent = types.SimpleNamespace(
        _session_db=db, _session_db_created=True, _persist_disabled=False, session_id=key,
        _session_persist_lock=None, _flushed_db_message_ids=set(), _flushed_db_message_session_id=None,
        _last_flushed_db_idx=0, _persist_user_message_idx=None, _persist_user_message_override=None,
        _persist_user_message_timestamp=None, _pending_cli_user_message=None)
    agent._ensure_db_session = lambda: None
    agent._flush_messages_to_session_db = AIAgent._flush_messages_to_session_db.__get__(agent, AIAgent)
    agent._flush_messages_to_session_db_unlocked = AIAgent._flush_messages_to_session_db_unlocked.__get__(agent, AIAgent)
    return agent


def _run_turn(session, db, key, text, reply):
    agent = _flush_agent(db, key)
    server._adopt_submit_user_row(session, agent, text, text)
    user_msg, _pending = _stage_turn_user_message(agent, text, text, None, None, None, None)
    messages = [user_msg]
    agent._persist_user_message_idx = 0
    agent._flush_messages_to_session_db(messages, [])
    agent._flush_messages_to_session_db(messages + [{"role": "assistant", "content": reply}], [])


def test_a_send_queued_behind_a_running_turn_keeps_its_id_through_the_drain(monkeypatch, tmp_path):
    from hermes_state_common import QUEUED_PROMPT_METADATA_KEY

    db = SessionDB(db_path=tmp_path / "state.db")
    sid, key = _desktop_session(monkeypatch, db)
    session = server._sessions[sid]
    session["agent"] = types.SimpleNamespace()
    try:
        server._ensure_session_db_row(session)
        db.append_message(key, "user", content="prompt A")
        with session["history_lock"]:
            session["running"] = True
            server._start_inflight_turn(session, "prompt A")
        queued = _submit(sid, "then the config", queued=True, client_submission_id="sub-q")["result"]
        assert queued == {"status": "queued"}
        # Durable at accept, still marked as never drained, and already naming its send.
        assert _user_rows(db, key)[-1] == (
            "then the config", {"submission_id": "sub-q", QUEUED_PROMPT_METADATA_KEY: True})

        db.append_message(key, "assistant", content="reply A")
        with session["history_lock"]:
            session["running"] = False
            server._clear_inflight_turn(session)
        monkeypatch.setattr(server, "_run_prompt_submit",
                            lambda rid, s, sess, text, **kw: _run_turn(sess, db, key, text, "reply B"))
        assert server._drain_queued_prompt("r2", sid, session) is True

        # The drain re-placed the row at the end: the live copy keeps the id and drops the marker.
        active = db.get_messages_as_conversation(key, repair_alternation=True, include_row_ids=True)
        assert [(r["role"], r["content"]) for r in active] == [
            ("user", "prompt A"), ("assistant", "reply A"), ("user", "then the config"), ("assistant", "reply B")]
        live = next(m for m in db.get_messages(key) if m.get("id") == active[2]["_row_id"])
        assert live["display_metadata"] == {"submission_id": "sub-q"}
    finally:
        server._sessions.pop(sid, None)
        db.close()
