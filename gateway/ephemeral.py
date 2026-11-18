"""Ephemeral (memory-isolated) channel helpers.

local patch 2026-09-24 nsfw-v2 (clawbro-local, new file — not upstream).

A ``channel_overrides`` entry with ``ephemeral: true`` marks a channel whose
sessions must stay out of long-term memory: no memory-provider recall or
retain, no memory/skills toolsets, no background review, and invisible to
``session_search`` from any other session. Threads inherit their parent
channel's entry, like every other channel override field.

Two independent signals identify an ephemeral session row in state.db, so a
filter keeps working after a restart AND after a config change:

* the durable ``_ephemeral`` marker the gateway writes into
  ``sessions.model_config`` (merge-safe, same mechanism as ``_delegate_from``);
* the row's routing identity (``chat_id`` / ``thread_id`` and the
  ``origin_json`` ``chat_id`` / ``thread_id`` / ``parent_chat_id``) matching a
  channel that is configured ephemeral right now — this also covers sessions
  that predate the marker.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Mapping, Optional

EPHEMERAL_MARKER = "_ephemeral"


def _truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _override_sections(config: Mapping[str, Any]) -> Iterable[Mapping[str, Any]]:
    """Yield every per-platform section that may carry ``channel_overrides``.

    Overrides live under ``platforms.<name>`` and, for top-level platform
    blocks bridged by ``gateway.config``, under ``<name>`` directly.
    """
    platforms = config.get("platforms")
    if isinstance(platforms, Mapping):
        for section in platforms.values():
            if isinstance(section, Mapping):
                yield section
    for key, section in config.items():
        if key == "platforms" or not isinstance(section, Mapping):
            continue
        if "channel_overrides" in section:
            yield section


def ephemeral_channel_ids(config: Optional[Mapping[str, Any]] = None) -> frozenset:
    """Ids of every ``channel_overrides`` entry with ``ephemeral: true``."""
    if config is None:
        try:
            from hermes_cli.config import load_config_readonly

            config = load_config_readonly() or {}
        except Exception:
            return frozenset()
    if not isinstance(config, Mapping):
        return frozenset()
    ids = set()
    for section in _override_sections(config):
        overrides = section.get("channel_overrides")
        if not isinstance(overrides, Mapping):
            continue
        for channel_id, entry in overrides.items():
            if isinstance(entry, Mapping) and _truthy(entry.get("ephemeral")):
                ids.add(str(channel_id))
    return frozenset(ids)


def _json_dict(raw: Any) -> dict:
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def session_row_is_ephemeral(
    row: Mapping[str, Any], channel_ids: Optional[Iterable[str]] = None
) -> bool:
    """True when a state.db ``sessions`` row belongs to an ephemeral channel.

    *channel_ids* defaults to :func:`ephemeral_channel_ids` of the live config.
    """
    if not row:
        return False
    if _truthy(_json_dict(row.get("model_config")).get(EPHEMERAL_MARKER)):
        return True
    ids = frozenset(
        str(c) for c in (ephemeral_channel_ids() if channel_ids is None else channel_ids)
    )
    if not ids:
        return False
    origin = _json_dict(row.get("origin_json"))
    for candidate in (
        row.get("chat_id"),
        row.get("thread_id"),
        origin.get("chat_id"),
        origin.get("thread_id"),
        origin.get("parent_chat_id"),
    ):
        if candidate not in (None, "") and str(candidate) in ids:
            return True
    return False
