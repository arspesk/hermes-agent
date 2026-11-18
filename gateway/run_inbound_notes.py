"""Model-only notes on inbound text and the authored text a user row persists without them.

Split out of ``gateway/run_inbound.py``. A note rides the model-bound ``message_text`` (and the
replay-only ``api_content`` sidecar); ``durable_inbound_text`` is what the transcript row stores.
"""

from __future__ import annotations

from typing import Any


def discord_triggering_note(message_id: Any) -> str:
    """Model-facing routing note for a Discord turn (rides the API-bound user message only)."""
    return (
        f"[Triggering message id: `{message_id}` — use as `message_id` for reply/react/pin "
        f"via the discord tools.]"
    )


def strip_discord_triggering_note(event: Any, message_text: Any) -> Any:
    """Authored text for the durable user row: peel off exactly the note
    ``_prepend_inbound_reply_context`` added for THIS event, if present. The note is a
    model instruction, not something the user wrote — persisted as ``content`` it renders
    verbatim in every transcript surface and pollutes FTS/memory (#71304, #114719). It
    keeps riding ``message_text`` (and the replay-only ``api_content`` sidecar)."""
    message_id = getattr(event, "message_id", None)
    if not message_id or not isinstance(message_text, str):
        return message_text
    prefix = f"{discord_triggering_note(message_id)}\n\n"
    return message_text.removeprefix(prefix)


def strip_wake_agent_note(event: Any, message_text: Any) -> Any:
    """Authored-side text for a self-injected wake: peel off the agent-only tail
    ``gateway.wake.deliver_wake`` appended for THIS event. The tail is fields and guidance for
    the woken agent; persisted as ``content`` it is what Desktop renders as the turn's bubble.
    It keeps riding ``message_text`` (and the replay-only ``api_content`` sidecar). Honoured only
    on internal events: a platform message cannot carry gateway metadata into this seam."""
    from gateway.wake import WAKE_AGENT_NOTE_KEY, WAKE_AGENT_NOTE_SEPARATOR
    note = (getattr(event, "metadata", None) or {}).get(WAKE_AGENT_NOTE_KEY)
    if not getattr(event, "internal", False) or not note or not isinstance(message_text, str):
        return message_text
    return message_text.removesuffix(f"{WAKE_AGENT_NOTE_SEPARATOR}{note}")


def durable_inbound_text(event: Any, message_text: Any) -> Any:
    """The user row's ``content``: the model-bound text minus every model-only note."""
    return strip_wake_agent_note(event, strip_discord_triggering_note(event, message_text))
