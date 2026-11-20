"""A mid-turn steer keeps the user's own words in the transcript.

Live receipt (2026-11-19, session 20261119_133849_e42476): a long kanban turn was compacted, so the turn's
prompt no longer survived verbatim. Every iteration's stale-anchor check then re-anchored the current-turn
index on the newest user-originated row (agent.log: ``131 -> 142``, ``152 -> 191``, ``191 -> 198``), and
each of those rows was a steer. The flush applied the turn's persist override to the anchored row, so the
three steers were stored with the original prompt in ``content`` and the steer marker pushed into
``api_content``: the transcript painted the opening prompt four times and never showed the three steers.
"""

import json
from unittest.mock import patch

from agent.prompt_builder import format_steer_marker, steer_user_row
from agent.turn_context import reanchor_current_turn_user_idx
from hermes_cli.web_routers.sessions import _project_for_display
from hermes_state import SessionDB
from run_agent import AIAgent

PROMPT = "Continue the work on 2 hermes finance epics from kanban boards"
STEER = "reassign all the cards on opencode to claude code"


def _agent(db: SessionDB, session_id: str) -> AIAgent:
    with (
        patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"}),
        patch("agent.model_metadata.fetch_model_metadata", return_value={}),
    ):
        agent = AIAgent(
            api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model", quiet_mode=True,
            session_db=db, session_id=session_id, skip_context_files=True, skip_memory=True,
        )
    agent._ensure_db_session()
    return agent


def test_reanchor_never_lands_on_a_steer_when_the_prompt_was_compacted_away():
    messages = [
        {"role": "user", "content": "an earlier typed message"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        steer_user_row(STEER),
    ]

    assert reanchor_current_turn_user_idx(messages, PROMPT) == 0


def test_the_turn_override_is_not_written_onto_a_steer_row(tmp_path):
    db = SessionDB(tmp_path / "state.db")
    try:
        agent = _agent(db, "steer-anchor")
        steer = steer_user_row(STEER)
        agent._persist_user_message_override = PROMPT
        agent._persist_user_message_timestamp = 5.0
        agent._persist_user_message_idx = 0  # the anchor sits on the steer, as in the live turn

        agent._flush_messages_to_session_db([steer], [])

        row = db.get_messages("steer-anchor")[0]
        assert row["content"] == steer["content"]
        assert row.get("api_content") is None
        assert row["timestamp"] != 5.0
    finally:
        db.close()


def test_the_override_still_lands_on_the_turns_own_prompt_row(tmp_path):
    db = SessionDB(tmp_path / "state.db")
    try:
        agent = _agent(db, "prompt-anchor")
        agent._persist_user_message_override = PROMPT
        agent._persist_user_message_idx = 0

        agent._flush_messages_to_session_db([{"role": "user", "content": PROMPT + "\n[api-only note]"}], [])

        assert db.get_messages("prompt-anchor")[0]["content"] == PROMPT
    finally:
        db.close()


def test_a_steer_stored_with_the_prompt_shows_the_steer_text_from_its_sidecar(tmp_path):
    """Rows already written by the bug: ``content`` holds the prompt, ``api_content`` the marker."""
    db = SessionDB(tmp_path / "state.db")
    try:
        db.create_session("stored", source="tui")
        db.append_message("stored", "user", PROMPT)
        db.append_message("stored", "assistant", "on it")
        db.append_message("stored", "user", PROMPT, display_kind="steer",
                          api_content=format_steer_marker(STEER).lstrip())
        rows = db.get_messages("stored")

        projected = _project_for_display(rows)
        assert projected[2]["display_content"] == STEER

        from tui_gateway import server  # session_history's bodies are bound onto server's globals

        shown = json.dumps(server._history_to_messages(db.get_messages_as_conversation("stored")))
        assert STEER in shown
        assert shown.count(PROMPT) == 1
    finally:
        db.close()
