"""Regression: a bot-created Discord handoff thread must add the human user as
a member, or it never shows up in their Threads browser.

Bug (2026-10-09): ``/handoff discord`` creates a Discord thread and only the
BOT joins it (member_count == 1). Discord's server-level Threads browser lists
only threads the user has *joined*, so the destination thread was invisible to
the person who ran ``/handoff`` — it looked like the handoff silently failed
(the row even recorded ``handoff_state='completed'``).

Fix: ``DiscordAdapter.create_handoff_thread`` now calls
``_add_handoff_thread_members`` after creating the thread, adding every
numeric entry of the adapter's allowlist as a thread member. Best-effort — a
per-user failure must never fail the handoff.
"""

import asyncio
import types

import pytest

from gateway.config import Platform
from plugins.platforms.discord import adapter as discord_adapter
from plugins.platforms.discord.adapter import DiscordAdapter


@pytest.fixture(autouse=True)
def _real_object_factory(monkeypatch):
    """Pytest mocks the ``discord`` module; give ``discord.Object`` a real
    ``id``-carrying stand-in so member ids are assertable."""
    monkeypatch.setattr(
        discord_adapter.discord,
        "Object",
        lambda *, id: types.SimpleNamespace(id=id),
        raising=False,
    )


class _FakeThread:
    def __init__(self):
        self.id = 123456789012345678
        self.added = []

    async def add_user(self, user):
        self.added.append(user.id)


def _bare_adapter(allowed):
    # Bypass __init__ (needs a live client); only the helper is exercised.
    a = object.__new__(DiscordAdapter)
    a.platform = Platform.DISCORD
    a._allowed_user_ids = set(allowed)
    return a


def test_adds_numeric_allowlisted_users():
    a = _bare_adapter({"111", "222"})
    t = _FakeThread()
    asyncio.run(a._add_handoff_thread_members(t))
    assert sorted(t.added) == [111, 222]


def test_skips_wildcard_and_usernames():
    a = _bare_adapter({"*", "someone#1234", "333"})
    t = _FakeThread()
    asyncio.run(a._add_handoff_thread_members(t))
    assert t.added == [333]


def test_no_allowlist_is_noop():
    a = _bare_adapter(set())
    t = _FakeThread()
    asyncio.run(a._add_handoff_thread_members(t))
    assert t.added == []


def test_missing_allowlist_attr_is_noop():
    a = object.__new__(DiscordAdapter)
    a.platform = Platform.DISCORD
    t = _FakeThread()
    asyncio.run(a._add_handoff_thread_members(t))
    assert t.added == []


def test_per_user_failure_is_swallowed():
    class _Boom:
        id = 999

        async def add_user(self, user):
            raise RuntimeError("no permission")

    a = _bare_adapter({"444"})
    # Must not raise even though add_user blows up.
    asyncio.run(a._add_handoff_thread_members(_Boom()))


def test_thread_without_add_user_is_noop():
    class _NoApi:
        id = 1

    a = _bare_adapter({"555"})
    asyncio.run(a._add_handoff_thread_members(_NoApi()))  # must not raise
