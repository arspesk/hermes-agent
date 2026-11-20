"""Client-facing projection helpers for model-only compaction carriers."""

from __future__ import annotations

import re

from typing import Any, Dict, Optional

from agent.context_compressor import (
    _INFLIGHT_TASK_REPLAY_HEADER, _LEAN_RECOVERY_HEADING, _LEAN_USER_MESSAGES_HEADING, _SUMMARY_END_MARKER,
    ContextCompressor, _content_text_for_contains, _part_text, _with_part_text, is_compaction_summary_message,
)
from agent.message_content import flatten_message_text


_COMPACTION_INTERNAL_FIELDS = (
    "tool_calls",
    "finish_reason",
    "reasoning",
    # Provider replay/metadata fields that ride the wire on every request but are invisible to
    # ``msg["content"]``/``msg["tool_calls"]`` accounting. Codex Responses sessions in particular carry
    # ``codex_reasoning_items`` blobs of ``encrypted_content`` that can dominate the serialized session (a
    # measured 214-turn session held ~115K tokens / 27% of its payload there — #55572).
    # ``reasoning_details`` is handled separately (see ``_reasoning_details_text_chars``): its signed/base64
    # envelope is excluded from the budget, mirroring the preflight estimator's exclusion in
    # ``model_metadata._estimate_message_tokens_without_images`` (#73298).
    # An assistant turn may carry only reasoning/thinking content with no visible text (extended-thinking
    # turns, thinking-only recovery responses). Such a turn is persisted with its reasoning fields and is
    # recallable from the transcript, but dropping it here as "empty" makes it vanish from the
    # resumed/reloaded session view while the desktop's reasoning disclosure has nothing to render. Keep it
    # when it carries reasoning so the "Thinking…" block still shows. (#44022)
    "reasoning_content",
    "reasoning_details",
    "codex_reasoning_items",
    "codex_message_items",
)


def _restates_inflight_request(message: dict[str, Any]) -> bool:
    """Whether the compressor appended the unfinished request to this carrier (the merged layout).

    Anchored on the LAST end marker like ``ContextCompressor._has_merged_inflight_replay``, so a header
    the summary merely quotes does not count; unlike it, the header need not follow the marker
    directly, because the replay is appended after any live content the carrier already held.
    """
    _, marker, after = _content_text_for_contains(message.get("content")).rpartition(_SUMMARY_END_MARKER)
    return bool(marker) and _INFLIGHT_TASK_REPLAY_HEADER in after


def _without_inflight_replay(content: Any) -> Any:
    """Carrier display content up to the restated in-flight request the compressor appended last.

    The merged layout appends ``\\n\\n<header>\\n<request>`` to the carrier's tail, so everything from
    the LAST header on is the restatement; anything before it is real prior-tail content and stays.
    Returns ``""`` (or ``[]``) when the restatement was all there was.
    """
    if isinstance(content, str):
        head, header, _ = content.rpartition(_INFLIGHT_TASK_REPLAY_HEADER)
        return head.rstrip() if header else content
    if isinstance(content, list):
        last = max((i for i, item in enumerate(content)
                    if _INFLIGHT_TASK_REPLAY_HEADER in (_part_text(item) or "")), default=None)
        if last is None:
            return content
        before = (_part_text(content[last]) or "").rpartition(_INFLIGHT_TASK_REPLAY_HEADER)[0].rstrip()
        kept = list(content[:last])
        if before:
            kept.append(_with_part_text(content[last], before))
        return kept
    return content


def project_compaction_message_for_display(message: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Return authentic transcript content, or ``None`` for a pure handoff.

    Model-facing recovery history retains the complete carrier. Display
    projections instead remove the handoff, inherited tool state, and internal
    reasoning while preserving any real prior-tail content or live user ask
    embedded in the carrier.
    """
    if not isinstance(message, dict):
        return None
    if not is_compaction_summary_message(message):
        return message.copy()

    projected = ContextCompressor._strip_context_summary_handoff_message(message)
    if projected is None:
        return None
    if _restates_inflight_request(message):
        # The request restated after the end marker is the model's copy of a user row that is still
        # stored and painted on its own; showing it here paints that request twice (#155495).
        content = _without_inflight_replay(projected.get("content"))
        if not content:
            return None
        projected = {**projected, "content": content}

    projected = projected.copy()
    for key in _COMPACTION_INTERNAL_FIELDS:
        projected.pop(key, None)
    # A safety-refused ask embedded in a composite carrier keeps its ``content_refused`` tag through
    # the unwrap, or a reopened chat would redraw it as an ordinary user bubble with no refused notice
    # (#149708 review): the model-facing handoff is gone, the user's live ask survives as a greyed
    # refused block. Every other carrier drops its internal ``display_kind`` as before.
    from agent.turn_failure_copy import CONTENT_REFUSED_DISPLAY_KIND
    if projected.get("display_kind") != CONTENT_REFUSED_DISPLAY_KIND:
        projected.pop("display_kind", None)
    return projected



# Lean-mode sections written for the model, not for a reader: the compacted turns' user messages
# quoted again, and the footer naming ``session_search`` (``ContextCompressor._augment_summary_lean``).
_MODEL_ONLY_SECTIONS = (_LEAN_USER_MESSAGES_HEADING, _LEAN_RECOVERY_HEADING)
_HISTORICAL_ONLY_LINE = "Historical only; newer protected-tail messages after this summary win."
_COMPACTED_COUNT = re.compile(r"The (\d+) compacted message\(s\) remain fully preserved")


def compaction_summary(message: Any) -> Optional[dict[str, Any]]:
    """What a compaction handoff tells a reader: ``{summary, compacted_messages}``, or ``None`` for any
    other message. ``summary`` is the summary as the compressor wrote it, without the model-facing
    preamble and end marker, prior-tail content or live ask merged into the carrier, the lean
    sections above and the snapshot's ranking line; ``compacted_messages`` is the count the recovery
    footer names (``None`` when it has none)."""
    if not is_compaction_summary_message(message):
        return None
    text = ContextCompressor._strip_summary_prefix(flatten_message_text(message.get("content")))
    sections = {}
    for heading in _MODEL_ONLY_SECTIONS:
        start = text.find(heading)
        if start >= 0:
            end = text.find("\n## ", start + len(heading))
            sections[heading] = text[start:end if end >= 0 else len(text)]
            text = text[:start] + (text[end + 1:] if end >= 0 else "")
    # The footer's count, never one a quoted user message happens to spell out (the quotes are cut first).
    counts = _COMPACTED_COUNT.findall(sections.get(_LEAN_RECOVERY_HEADING, text))
    text = "\n".join(line for line in text.splitlines() if line.strip() != _HISTORICAL_ONLY_LINE)
    return {"summary": re.sub(r"\n{3,}", "\n\n", text).strip(),
            "compacted_messages": int(counts[-1]) if counts else None}
