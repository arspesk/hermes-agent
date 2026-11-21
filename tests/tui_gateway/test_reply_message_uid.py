"""The live reply carries its stored row's stable ``message_uid``.

Compaction rewrites row ids but keeps uids, so a client that binds a streamed
reply to its saved copy by row id paints it twice after a compaction or a
reconnect. These pin the uid onto ``message.interim`` and ``message.complete``.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from agent.stream_delivery import StreamDeliveryMixin


def _agent(callback):
    agent = SimpleNamespace(_hold_stream=False, interim_assistant_callback=callback,
                            clarify_context_callback=None, recorded=[])
    agent._record_delivered_interim_text = agent.recorded.append
    return agent


def test_interim_delivery_hands_the_stored_uid_to_a_callback_that_takes_it():
    seen = []
    agent = _agent(lambda text, *, already_streamed=False, message_uid=None: seen.append((text, message_uid)))

    StreamDeliveryMixin._deliver_interim(agent, "On it.", already_streamed=True, record=["On it."],
                                         message_uid="uid-433335")

    assert seen == [("On it.", "uid-433335")]
    assert agent.recorded == ["On it."]


def test_interim_delivery_keeps_older_callbacks_working():
    seen = []
    agent = _agent(lambda text, *, already_streamed=False: seen.append(text))

    StreamDeliveryMixin._deliver_interim(agent, "On it.", already_streamed=False, record=["On it."],
                                         message_uid="uid-433335")

    assert seen == ["On it."]
    assert agent.recorded == ["On it."]


def test_tui_interim_event_carries_message_uid():
    from tui_gateway.server import _agent_cbs

    emitted = []
    with patch("tui_gateway.server._load_cfg", return_value={}), \
         patch("tui_gateway.server._emit", side_effect=lambda t, s, p=None: emitted.append((t, p))):
        _agent_cbs("sid")["interim_assistant_callback"]("On it.", already_streamed=True, message_uid="uid-1")

    assert emitted == [("message.interim", {"text": "On it.", "already_streamed": True, "message_uid": "uid-1"})]


def test_final_reply_uid_names_the_row_holding_the_final_text():
    from tui_gateway.prompt_turn import _final_reply_uid

    result = {"messages": [
        {"role": "user", "content": "go", "message_uid": "u-prompt"},
        {"role": "assistant", "content": "Checking.", "tool_calls": [{"id": "c1"}], "message_uid": "u-interim"},
        {"role": "tool", "content": "ok", "tool_call_id": "c1", "message_uid": "u-tool"},
        {"role": "assistant", "content": "Done: all green.", "message_uid": "u-final"},
    ]}

    assert _final_reply_uid(result, "Done: all green.") == "u-final"
    # An interrupted turn whose final text is the interim segment binds to that row.
    assert _final_reply_uid({"messages": result["messages"][:2]}, "Checking.") == "u-interim"


def test_final_reply_uid_never_reaches_past_the_prompt_or_guesses():
    from tui_gateway.prompt_turn import _final_reply_uid

    earlier = [
        {"role": "assistant", "content": "Same words.", "message_uid": "u-old"},
        {"role": "user", "content": "again", "message_uid": "u-prompt"},
    ]

    assert _final_reply_uid({"messages": earlier}, "Same words.") is None
    assert _final_reply_uid({"messages": earlier}, "") is None
    assert _final_reply_uid("not a dict", "x") is None
