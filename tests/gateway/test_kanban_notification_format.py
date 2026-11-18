"""Kanban notifications read as three plain lines for the person; the woken agent keeps its fields.

Human text (the passive ping, the wake turn's transcript row, the Desktop session poller):
status + title, then `t_id` · people · board, then the result or feedback cut at a word boundary.
The wake's fields and guidance ride the model-bound message only (``gateway.wake`` agent note).
"""
import asyncio

import pytest

from agent.session_persistence import durable_user_row_content
from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.wake import WAKE_AGENT_NOTE_KEY, WAKE_AGENT_NOTE_SEPARATOR, deliver_wake
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn

LONG_SUMMARY = (
    "Read the local Hermes source and produced lane-l2.md: per-key default, exact file:line where each "
    "kanban key is read, and whether the gateway reads it every tick or only at boot. Headline evidence: "
    "auto_decompose is read at boot only (gateway/run.py), dispatch_interval_seconds every tick."
)
AGENT_ONLY = ("decompose", "Inspect the", "duplicate task", "hermes kanban", "[kanban]")


class RecordingAdapter:
    def __init__(self):
        self.sent = []
        self.handled = []

    async def send(self, chat_id, text, metadata=None):
        self.sent.append(text)

    async def handle_message(self, event):
        self.handled.append(event)
        event._gateway_accepted = True


async def _run_one_tick(monkeypatch, runner):
    real_sleep = asyncio.sleep

    async def fake_sleep(delay):
        if delay == 5:
            return
        runner._running = False
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    await runner._kanban_notifier_watcher(interval=1)


def _deliver(monkeypatch, tmp_path, kind, payload, *, title="Fix notifier wording", assignee="researcher"):
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "kanban.db"))
    kb.init_db()
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title=title, assignee=assignee, session_id="agent:main:discord:thread:th-1")
        kbn.add_notify_sub(conn, task_id=tid, platform="discord", chat_id="th-1", chat_type="thread",
                           delivery_mode="notify+wake")
        kb._append_event(conn, tid, kind, payload)
    finally:
        conn.close()
    adapter = RecordingAdapter()
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._running = True
    runner.adapters = {Platform.DISCORD: adapter}
    runner._kanban_sub_fail_counts = {}
    runner._kanban_dispatcher_lock_handle = object()
    asyncio.run(_run_one_tick(monkeypatch, runner))
    return tid, adapter


CASES = [
    ("completed", {"summary": "lane-l2.md written; 3 keys verified."},
     "✅ Done", "@researcher", "lane-l2.md written; 3 keys verified."),
    ("review_requested", {"summary": "PR-ready diff; 41 tests pass.\nDetails follow."},
     "👀 Ready for review", "@researcher", "PR-ready diff; 41 tests pass. Details follow."),
    ("changes_requested", {"reason": "Three table rows are wrong.", "reviewer": "reviewer", "implementer": "default"},
     "🛑 Changes requested", "reviewer @reviewer → back to @default", "Three table rows are wrong."),
    ("blocked", {"reason": "needs the new key", "kind": "needs_input"},
     "⏸ Blocked", "@researcher", "needs the new key"),
    ("gave_up", {"failures": 2, "error": "SearXNG returned 429"},
     "⛔ Gave up after 2 tries", "@researcher", "Last error: SearXNG returned 429"),
    ("timed_out", {"limit_seconds": 3600},
     "⏱ Timed out (retrying)", "@researcher", "Stopped at its 60-minute limit."),
    ("crashed", {}, "💥 Worker crashed (retrying)", "@researcher", None),
    ("block_loop_detected", {"reason": "waiting on GitHub token", "kind": "transient", "recurrences": 3},
     "🧭 Needs triage", "@researcher", "Blocked 3× for the same cause: waiting on GitHub token"),
]


@pytest.mark.parametrize("kind,payload,status,people,detail", CASES, ids=[c[0] for c in CASES])
def test_ping_and_wake_lead_with_three_plain_lines(tmp_path, monkeypatch, kind, payload, status, people, detail):
    tid, adapter = _deliver(monkeypatch, tmp_path, kind, payload)

    expected = [f"{status} · Fix notifier wording", f"`{tid}` · {people} · board default"]
    if detail is not None:
        expected.append(detail)
    assert adapter.sent == ["\n".join(expected)]
    assert not any(marker in adapter.sent[0] for marker in AGENT_ONLY)

    # The wake turn shows the same block; the agent's fields and guidance follow as its note.
    (wake,) = adapter.handled
    note = wake.metadata[WAKE_AGENT_NOTE_KEY]
    assert wake.internal is True
    assert wake.text == adapter.sent[0] + WAKE_AGENT_NOTE_SEPARATOR + note
    assert note.startswith(f"[kanban] Task {tid} ")
    assert "Title: Fix notifier wording\nAssignee: @researcher\nBoard: default" in note
    assert "not a request to decompose the task again" in note


def test_detail_is_cut_at_a_word_boundary_and_the_agent_keeps_the_whole_handoff(tmp_path, monkeypatch):
    _, adapter = _deliver(monkeypatch, tmp_path, "completed", {"summary": LONG_SUMMARY})

    detail = adapter.sent[0].split("\n")[2]
    assert len(detail) <= 280 and detail.endswith("…")
    kept = detail[:-1]
    assert LONG_SUMMARY.startswith(kept) and LONG_SUMMARY[len(kept)] == " "
    assert f"Result: {LONG_SUMMARY}" in adapter.handled[0].metadata[WAKE_AGENT_NOTE_KEY]


def test_changes_requested_feedback_reaches_the_agent_in_full(tmp_path, monkeypatch):
    reason = "Three table rows are wrong. " + "The fail-closed behaviour is described backwards. " * 8
    _, adapter = _deliver(monkeypatch, tmp_path, "changes_requested",
                            {"reason": reason, "reviewer": "reviewer", "implementer": "default"})

    assert len(adapter.sent[0].split("\n")[2]) <= 280
    note = adapter.handled[0].metadata[WAKE_AGENT_NOTE_KEY]
    assert f"Review feedback: {' '.join(reason.split())}\n" in note
    assert "do not create a duplicate task" in note


def _runner() -> GatewayRunner:
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(group_sessions_per_user=False)
    runner.adapters = {}
    runner._model = "test-model"
    runner._base_url = ""
    return runner


def _source() -> SessionSource:
    return SessionSource(platform=Platform.DISCORD, chat_id="th-1", chat_type="thread")


@pytest.mark.asyncio
async def test_wake_note_rides_the_model_text_but_not_the_transcript_row():
    """Real inbound prep → persist seam: the model gets the note, the user row keeps the human block
    (what Desktop renders as the turn), and the note survives as the replay-only api_content."""
    human = "✅ Done · Fix notifier wording\n`t_1` · @researcher · board default\nlane-l2.md written."
    note = "[kanban] Task t_1 completed.\nTitle: Fix notifier wording"
    adapter = RecordingAdapter()
    adapter.supports_async_delivery = True
    await deliver_wake(adapter, text=human, agent_note=note, source=_source())
    (event,) = adapter.handled

    runner = _runner()
    model_text = await runner._prepare_inbound_message_text(event=event, source=event.source, history=[])
    message_text, persist_user_message, _ts = runner._hmwa_apply_message_timestamp(event, model_text)

    assert message_text == f"{human}{WAKE_AGENT_NOTE_SEPARATOR}{note}"
    assert persist_user_message == human

    agent = type("Agent", (), {"_persist_user_message_override": persist_user_message})()
    content, api_content = durable_user_row_content(agent, {"role": "user"}, message_text, None)
    assert (content, api_content) == (human, message_text)


@pytest.mark.asyncio
async def test_platform_message_cannot_strip_its_own_text_with_wake_metadata():
    text = f"hello{WAKE_AGENT_NOTE_SEPARATOR}keep me"
    event = MessageEvent(text=text, source=_source(), metadata={WAKE_AGENT_NOTE_KEY: "keep me"})

    runner = _runner()
    model_text = await runner._prepare_inbound_message_text(event=event, source=event.source, history=[])
    _message_text, persist_user_message, _ts = runner._hmwa_apply_message_timestamp(event, model_text)

    assert persist_user_message.endswith("keep me")


def test_selfposted_wake_carries_human_block_then_note(monkeypatch):
    """api_server has no model-only channel: one text, the human block first."""
    import gateway.wake as wake_mod

    posts = []

    class StatelessAdapter:
        supports_async_delivery = False

    async def fake_self_post(adapter, *, text, session_id, **_):
        posts.append(text)

    monkeypatch.setattr(wake_mod, "_self_post_chat_completion", fake_self_post)
    asyncio.run(deliver_wake(StatelessAdapter(), text="✅ Done · x", agent_note="[kanban] note", session_id="sess-1"))
    assert posts == [f"✅ Done · x{WAKE_AGENT_NOTE_SEPARATOR}[kanban] note"]


def test_desktop_session_poller_uses_the_same_human_text():
    from types import SimpleNamespace

    from gateway.kanban_watchers_notifier import format_human_event
    from tui_gateway.session_notifications import _format_kanban_event_text

    task = SimpleNamespace(title="Audit cron jobs", assignee="researcher", result=None)
    ev = SimpleNamespace(kind="completed", payload={"summary": "3 stale jobs found"})
    text = _format_kanban_event_text({"task_id": "t_9"}, task, ev, "default")
    assert text == "✅ Done · Audit cron jobs\n`t_9` · @researcher · board default\n3 stale jobs found"
    assert text == format_human_event(task, "t_9", ev, "default")


@pytest.mark.asyncio
async def test_queued_wake_persists_the_human_block_only():
    """A wake that waited behind a busy turn drains through the queued follow-up path: same split."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock

    human, note = "⏸ Blocked · Rotate the key\n`t_2` · @default · board default", "[kanban] Task t_2 blocked"
    runner = _runner()
    runner._MAX_INTERRUPT_DEPTH = 8
    runner._run_agent = AsyncMock(return_value={"final_response": "done", "messages": []})
    runner._run_agent_deliver_first_response = AsyncMock()
    runner._is_goal_continuation_event = MagicMock(return_value=False)
    runner._session_key_for_source = MagicMock(return_value="agent:main:discord:thread:th-1")
    runner._prepare_profile_scoped_inbound_message_text = AsyncMock(
        return_value=f"{human}{WAKE_AGENT_NOTE_SEPARATOR}{note}")
    runner._reply_anchor_for_event = MagicMock(return_value=None)
    runner._delivery_adapter_for = MagicMock(return_value=None)
    runner._refresh_agent_cache_message_count = AsyncMock()
    runner._pinned_channel_inputs = MagicMock(side_effect=lambda key, prompt, source, internal: (prompt, source))
    source = _source()
    turn_ctx = SimpleNamespace(
        source=source, session_id="sid", session_key="agent:main:discord:thread:th-1", run_generation=1,
        _interrupt_depth=0, history=[], _status_thread_metadata=None, context_prompt=None, result_holder=[None],
    )
    pending_event = SimpleNamespace(
        source=source, message_id=None, channel_prompt=None, message_type=None, internal=True,
        metadata={WAKE_AGENT_NOTE_KEY: note}, reply_expected=None,
    )

    await GatewayRunner._run_agent_queued_followup(
        runner, turn_ctx, adapter=None, pending=human, pending_event=pending_event,
        response="resp", result={"interrupted": True, "messages": []}, stream_task=None,
    )

    kwargs = runner._run_agent.await_args.kwargs
    assert kwargs["message"] == f"{human}{WAKE_AGENT_NOTE_SEPARATOR}{note}"
    assert kwargs["persist_user_message"] == human
