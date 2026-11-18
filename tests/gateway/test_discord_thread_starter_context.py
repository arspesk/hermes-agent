"""Thread starter stubs hydrate bot-authored parent messages for history only."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import discord
import pytest

from gateway.platforms.helpers import MessageDeduplicator
from plugins.platforms.discord.adapter import DiscordAdapter


@pytest.fixture
def context():
    adapter = object.__new__(DiscordAdapter)
    adapter.platform = SimpleNamespace(value="discord")
    adapter.config = SimpleNamespace(extra={"history_backfill_limit": 10})
    bot = SimpleNamespace(id=99, bot=True, display_name="Hermes")
    adapter._client = SimpleNamespace(user=bot)
    adapter._dedup = MessageDeduplicator()
    adapter._last_self_message_id = {}
    adapter._nonconversational_messages = set()
    adapter._get_allow_bots = Mock(return_value="none")
    adapter._is_sender_authorized = Mock(return_value=True)
    channel = Mock(spec=discord.Thread)
    channel.id = 7
    channel.parent = SimpleNamespace(fetch_message=AsyncMock())
    starter = Mock(spec=discord.Message)
    starter.id = 7
    starter.type = discord.MessageType.default
    starter.author = bot
    starter.content = starter.clean_content = "Both fixes are ready to commit."
    starter.attachments = []
    stub = SimpleNamespace(
        id=8, type=discord.MessageType.thread_starter_message,
        author=bot, content="", clean_content="", attachments=[], channel=channel,
        reference=SimpleNamespace(resolved=starter, message_id=7),
    )

    def history(**kwargs):
        async def messages():
            yield stub
        return messages()

    channel.history = Mock(side_effect=history)
    channel.parent.fetch_message.return_value = starter
    return adapter, channel, starter, stub


@pytest.mark.asyncio
async def test_bot_starter_resolved_reference_included(context):
    adapter, channel, starter, _ = context
    text = await adapter._fetch_channel_context(channel, before=SimpleNamespace(id=10))
    assert f"[thread starter] [Hermes [bot]] {starter.content}" in text
    channel.parent.fetch_message.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("message_id", [7, None])
@pytest.mark.parametrize("resolved", [None, SimpleNamespace()])
async def test_starter_fetch_fallback(context, message_id, resolved):
    adapter, channel, starter, stub = context
    stub.reference = SimpleNamespace(resolved=resolved, message_id=message_id)
    text = await adapter._fetch_channel_context(channel, before=SimpleNamespace(id=10))
    assert "[thread starter]" in text and starter.content in text
    channel.parent.fetch_message.assert_awaited_once_with(7)


@pytest.mark.asyncio
@pytest.mark.parametrize("fetch", [False, True])
async def test_user_authored_starter_excluded(context, fetch):
    adapter, channel, starter, stub = context
    starter.author = SimpleNamespace(id=42, bot=False, display_name="Alice")
    stub.author = starter.author
    if fetch:
        stub.reference.resolved = None
    assert await adapter._fetch_channel_context(channel, before=SimpleNamespace(id=10)) == ""


@pytest.mark.asyncio
async def test_fetch_failure_skips_starter_and_preserves_history(context, caplog):
    adapter, channel, _, stub = context
    stub.reference.resolved = None
    channel.parent.fetch_message.side_effect = RuntimeError("unavailable")
    reply = SimpleNamespace(
        id=9, type=discord.MessageType.default, content="commit both", clean_content="commit both",
        author=SimpleNamespace(id=42, bot=False, display_name="Alice"), attachments=[],
    )

    def history(**kwargs):
        async def messages():
            yield reply
            yield stub
        return messages()

    channel.history.side_effect = history
    caplog.set_level("DEBUG", logger="plugins.platforms.discord.adapter")
    text = await adapter._fetch_channel_context(
        channel, before=SimpleNamespace(id=10), reply_target=stub,
    )
    assert "[Alice] commit both" in text
    assert "[thread starter]" not in text
    assert "Failed to resolve thread starter" in caplog.text
    channel.parent.fetch_message.assert_awaited_once_with(7)


@pytest.mark.asyncio
async def test_starter_outside_thread_excluded(context):
    adapter, channel, _, stub = context
    channel.__class__ = discord.TextChannel
    stub.author = SimpleNamespace(id=42, bot=False)
    assert await adapter._fetch_channel_context(channel, before=SimpleNamespace(id=10)) == ""
    channel.parent.fetch_message.assert_not_awaited()


def test_admission_rejects_thread_starter(context):
    adapter, _, _, stub = context
    # A non-self author ensures rejection reaches the message-type gate.
    stub.author = SimpleNamespace(id=42, bot=False)
    assert adapter._discord_message_admission(stub, claim=False) == (False, False)
