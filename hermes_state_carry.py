"""Identity carry for re-inserted transcript rows: a compaction or rotation hands its carried tail back as
message dicts, and these keep each copy the same logical message as the durable original it repeats (same
timestamp, same stored text), so display reads fold the generations and nothing the user wrote is edited."""

from __future__ import annotations

import json
import logging
from typing import Any

from agent.message_metadata import MESSAGE_UID, TYPED_ASK, _is_empty_content
from hermes_cli.timefmt import coerce_epoch
from hermes_state_common import _placeholders
from hermes_state_messages import _parse_tool_calls, _scrub_surrogates

logger = logging.getLogger("hermes_state")  # caplog tests pin the origin module's name

_UID_CHUNK = 500


def _flatten_part_text(content: Any) -> str:
    """Text of a part list, joined the way the DB projection joins text parts."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "\n".join(
        str(part.get("text", "")) if isinstance(part, dict) and part.get("type") == "text" else ""
        for part in content
    ).strip()


def _without_image_marker_lines(text: str) -> str:
    """*text* without the DB projection's image markers (``[Image attached at: ...]`` / ``[screenshot]``)."""
    kept = [
        line for line in text.split("\n")
        if not (line.startswith("[Image attached at: ") or line.startswith("[screenshot"))
    ]
    return "\n".join(kept).strip()


def _lost_image_parts(carried_content: Any, stored: Any) -> bool:
    """True when the carried copy is the original's text with its image parts dropped."""
    if not isinstance(stored, str) or not isinstance(carried_content, list):
        return False
    if any(isinstance(part, dict) and part.get("type") in {"image", "image_url", "input_image"}
           for part in carried_content):
        return False
    if "[screenshot" not in stored and "[Image attached at: " not in stored:
        return False
    return _flatten_part_text(carried_content) == _without_image_marker_lines(stored)


class SessionCarryMixin:
    """Carry the durable original's identity onto re-inserted carried rows (mixed into ``SessionDB``)."""

    def _carry_parent_timestamps(self, conn, parent_session_id: str, messages: list[dict[str, Any]]) -> None:
        """Adopt the durable parent row's timestamp onto carried handoff rows so the re-inserted child row keeps
        the original's display identity (see _display_dedupe_key). Idempotent; never overwrites a timestamp the
        dict already carries; rows with no match keep their caller-supplied/now_ts value.

        Content identity = _display_dedupe_key's content key minus the timestamp (role, encoded content,
        tool_call_id, encoded tool_calls, tool_name). Donors are the parent's ACTIVE rows, consumed first-match-wins in id
        order so two identical-content turns cannot both grab the same parent row. Best-effort: on any error
        the insert falls back to today's behavior (publish-time stamp) and never breaks publish.
        """
        try:
            candidates = [i for i, msg in enumerate(messages)
                if isinstance(msg, dict) and coerce_epoch(msg.get("timestamp"), field="message timestamp") is None]
            if not candidates:
                return
            donors: dict[tuple[Any, ...], list[Any]] = {}
            for row in conn.execute(
                    "SELECT id, role, content, timestamp, tool_call_id, tool_calls, tool_name FROM messages "
                    "WHERE session_id = ? AND active = 1 ORDER BY id", (parent_session_id,)).fetchall():
                donors.setdefault((row["role"], row["content"], row["tool_call_id"], row["tool_calls"],
                    row["tool_name"]), []).append(row["timestamp"])
            for i in candidates:
                msg = messages[i]
                tool_calls = _parse_tool_calls(msg.get("tool_calls"))
                key = (msg.get("role", "unknown"), self._encode_content(msg.get("content")),
                    msg.get("tool_call_id"), json.dumps(tool_calls) if tool_calls else None,
                    _scrub_surrogates(msg.get("tool_name")))
                queue = donors.get(key)
                if queue:
                    msg["timestamp"] = queue.pop(0)
        except Exception:
            return  # Best-effort: a failed carry falls back to the publish-time stamp, never breaks publish.

    def _carried_originals(self, conn, session_id: str, uids: list[str]) -> dict[str, Any]:
        """The durable row each uid names IN *session_id*, preferring real content then the live copy then the
        first id. Scoped to the donor session: the messages table's index leads with session_id, and a uid from
        another conversation must never donate its text (an unscoped uid lookup full-scans every session)."""
        originals: dict[str, Any] = {}
        for start in range(0, len(uids), _UID_CHUNK):
            chunk = uids[start:start + _UID_CHUNK]
            rows = conn.execute(
                f"SELECT message_uid, role, content, display_metadata, active, id FROM messages "
                f"WHERE session_id = ? AND message_uid IN ({_placeholders(chunk)}) ORDER BY id",
                (session_id, *chunk)).fetchall()
            best: dict[str, tuple[Any, ...]] = {}
            for row in rows:
                score = (not _is_empty_content(self._decode_content(row["content"])), row["active"])
                current = best.get(row["message_uid"])
                if current is None or score > current[0]:
                    best[row["message_uid"]] = (score, row)
            originals.update({uid: row for uid, (_score, row) in best.items()})
        return originals

    def _carry_durable_content(self, conn, session_id: str, messages: list[dict[str, Any]]) -> None:
        """Give a carried user/assistant copy its durable original's stored text back when the copy lost it.

        A resumed/rotated agent hands back the live dicts compaction assembled. Three shapes silently stop
        being the same logical message as their durable original: the loader's view lens (sanitized and
        stripped, pr-137468), an emptied copy (content ``""`` while the uid, timestamp and typed-ask stamp
        survive -- kept as a defensive restore, since no in-repo producer is pinned to emptying a copy), and
        a copy whose image parts were dropped in favour of the original's flattened text. The original is named by the dict's
        ``message_uid`` within the donor *session_id* and any difference beyond those shapes is a real edit
        and is kept as written.
        Best-effort: on any error the dicts are inserted as they are, and the failure is logged.
        """
        try:
            carried: dict[str, list[dict[str, Any]]] = {}
            for msg in messages:
                uid = msg.get(MESSAGE_UID) if isinstance(msg, dict) else None
                if uid and msg.get("role") in ("user", "assistant"):
                    carried.setdefault(uid, []).append(msg)
            if not carried:
                return
            originals = self._carried_originals(conn, session_id, list(carried))
            for uid, copies in carried.items():
                row = originals.get(uid)
                if row is None:
                    continue
                stored = self._decode_content(row["content"])
                if _is_empty_content(stored) or row["role"] not in ("user", "assistant"):
                    continue
                durable_metadata = self._decode_display_metadata(row["display_metadata"])
                durable_ask = (durable_metadata or {}).get(TYPED_ASK)
                for msg in copies:
                    if msg.get("role") != row["role"]:
                        continue
                    content = msg.get("content")
                    carried_ask = (msg.get("display_metadata") or {}).get(TYPED_ASK)
                    if durable_ask is not None and carried_ask is not None and durable_ask != carried_ask:
                        continue  # a different ask under the same uid is a real edit
                    emptied = _is_empty_content(content)
                    if not (
                        emptied or _lost_image_parts(content, stored) or (
                            isinstance(content, str) and content != stored
                            and self._loaded_view_content(msg["role"], stored) == content)
                    ):
                        continue
                    msg["content"] = stored
                    if emptied and durable_metadata is not None:
                        # The row must stay a faithful carrier: the emptied copy's metadata no longer
                        # describes the text it now carries.
                        msg["display_metadata"] = dict(durable_metadata)
                    if isinstance(msg.get("api_content"), str):
                        msg.pop("api_content", None)  # the pre-carry sidecar describes the old bytes
        except Exception:
            # Best-effort boundary: the copy keeps the caller's text, exactly as before this carry existed.
            logger.warning("carry of durable message text failed; inserting the carried rows as given", exc_info=True)
