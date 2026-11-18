"""A Kanban wake with an agent-only note commits to the session FIFO (it used to be refused as
``invalid_params``), the model-bound text keeps the note, and the stored card is the human block."""

import asyncio

import pytest

from tests.gateway.test_wake_during_restart_drain_authority import (
    admissions, authority_route, start_human_turn,
)
from tests.waiting import async_wait_until

HUMAN = "✅ Done · build the thing\n`t_1` · @worker · board default"
NOTE = "[kanban] Task t_1 completed. Inspect the board before creating follow-up tasks."


@pytest.mark.asyncio
async def test_wake_with_agent_note_commits_to_the_fifo(monkeypatch):
    from hermes_state_runtime import list_session_admissions
    from gateway.wake import WAKE_AGENT_NOTE_SEPARATOR, deliver_wake

    executed = []
    runner, adapter, authority, source = await authority_route(monkeypatch, executed)
    await start_human_turn(runner, adapter, authority, source, None)
    await asyncio.wait_for(deliver_wake(adapter, text=HUMAN, source=source, agent_note=NOTE), 10)
    await async_wait_until(
        lambda: admissions(runner, authority, source) == [("messaging", "terminal"), ("automation", "terminal")],
        what="the wake turn to settle",
    )
    assert executed[-1] == f"{HUMAN}{WAKE_AGENT_NOTE_SEPARATOR}{NOTE}"  # the model sees the note
    owner = runner.session_store.peek_session_id(runner.session_store._generate_session_key(source))
    wake = list_session_admissions(authority.db, session_id=owner, pending_only=False)[-1]["payload"]
    stored = repr(wake.get("native_text_v1", {}).get("automation") or wake.get("local_automation_v1"))
    assert HUMAN.splitlines()[0] in stored and NOTE not in stored  # the card is the human block only
