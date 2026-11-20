"""One logical message must paint once across a compaction seam (#137287/#155151).

A rotation hands its carried tail back as live message dicts. The copy repeats the original's
``message_uid`` and timestamp, but not always its content: a user turn whose injected context
(recalled memory, image parts) was flattened into the durable row, or a copy whose content was
emptied before publication, used to project as a second bubble AFTER the compaction marker — the
transcript visibly ran backwards over the user's own message.

The live receipt (read-only, 2026-11-19): parent row 420909 and child row 420977 shared uid
``4ff659ab90b04347ad9fe898bf7253a1`` at ts 1795128284.014117; the parent held the flattened
2,145-char user turn, the child copy held the same turn as a ``\x00json:[...]`` part-list
sidecar (sqlite ``length()`` reads 0 through the leading NUL; a plain Python read is 75,093
chars) with the same ``display_metadata`` (``typed_ask``). ``get_messages(child,
include_ancestors=True)`` painted the child copy at index 467, a 9-minute backwards jump.

``_carry_durable_content`` restores the durable text before the copy is inserted; the display
read additionally folds same-uid twins so rows already stored that way (the live DB) fold too.
"""

from __future__ import annotations

import pytest

from agent.session_persistence import _durable_content
from hermes_state import SessionDB

SID = "parent"
CHILD = "child"
TS = 1_795_128_284.014117
ASK = "dude we ahve hiku 5.5 wtf???\n@image:/tmp/upload_zc8cqkm8.png"
ASK_TEXT = "dude we ahve hiku 5.5 wtf???"
STORED_TEXT = (
    f"{ASK_TEXT}\n[Image attached at: /tmp/upload_zc8cqkm8.png]\n[screenshot]\n"
    "<memory-context>\n- a recalled note\n</memory-context>\n[Conduit: health data]"
)
SUMMARY_TEXT = "## Earlier turns\n- the reviewer was reclaimed"


def _user_turn(db: SessionDB) -> dict:
    """Store the image-bearing turn the way the live flush does: parts in, flattened text durable."""
    live = {
        "role": "user",
        "content": [
            {"type": "text", "text": ASK_TEXT},
            {"type": "text", "text": "[Image attached at: /tmp/upload_zc8cqkm8.png]"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            {"type": "text", "text": "<memory-context>\n- a recalled note\n</memory-context>\n[Conduit: health data]"},
        ],
        "timestamp": TS,
        "display_metadata": {"typed_ask": ASK},
    }
    db.append_messages_batch(SID, [live])
    # The flush stores the text-only projection of the parts (_db_flush_row -> _durable_content);
    # the live dict keeps the parts. Rewrite the row the same way so the seam sees the real shape.
    db._execute_write(lambda conn: conn.execute(
        "UPDATE messages SET content = ? WHERE message_uid = ?",
        (_durable_content(live["content"]), live["message_uid"])))
    return live


def _seed_parent(db: SessionDB) -> dict:
    """Parent: the carrier user turn plus the assistant reply that followed it."""
    db.create_session(SID, source="cli")
    turn = _user_turn(db)
    db.append_message(SID, "assistant", "Checking whether Haiku 5.5 exists.", timestamp=TS + 14.0)
    return turn


def _publish(db: SessionDB, carried: dict) -> None:
    db.publish_compression_child(
        parent_session_id=SID, child_session_id=CHILD, source="cli",
        messages=[
            {"role": "user", "content": f"[CONTEXT COMPACTION — REFERENCE ONLY]\n{SUMMARY_TEXT}",
             "_compressed_summary": True},
            carried,
        ],
        require_compression_lease=False,
    )


def _user_rows(rows: list[dict]) -> list[dict]:
    return [m for m in rows if m.get("role") == "user" and m.get("_compressed_summary") is not True]


def _visible_content(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    return "\n".join(
        str(part.get("text", "")) if isinstance(part, dict) else str(part) for part in content or []
    )


class TestPublishedCarry:
    def test_emptied_carry_keeps_the_real_text_and_paints_once(self, tmp_path):
        """A defensive shape, not the live receipt: the carried dict repeats uid/timestamp/typed_ask
        with content emptied. No in-repo writer empties a user list and the live row is actually a
        parts sidecar, so the producer is not pinned; the carry restores an emptied copy regardless.
        Both the lineage read and the single-session page must show the message once, with its text,
        in the original position."""
        db = SessionDB(tmp_path / "state.db")
        try:
            turn = _seed_parent(db)
            carried = {
                "role": "user", "content": "", "timestamp": TS,
                "message_uid": turn["message_uid"], "display_metadata": {"typed_ask": ASK},
            }
            _publish(db, carried)

            stored = db.get_messages(CHILD)
            users = _user_rows(stored)
            assert [m["content"] for m in users] == [STORED_TEXT]  # the carry restored the row
            assert users[0]["display_metadata"]["typed_ask"] == ASK

            lineage = db.get_messages(CHILD, limit=100, include_ancestors=True)
            uid_rows = [m for m in _user_rows(lineage) if m.get("message_uid") == turn["message_uid"]]
            assert len(uid_rows) == 1
            assert _visible_content(uid_rows[0]) == STORED_TEXT
            painted = [m for m in _user_rows(lineage) if ASK_TEXT in _visible_content(m)]
            assert len(painted) == 1
            # The one bubble sits before its assistant reply and before the compaction marker,
            # not after it (the 9-minute backwards jump).
            index = lineage.index(uid_rows[0])
            reply = next(i for i, m in enumerate(lineage)
                         if m.get("role") == "assistant" and "Haiku 5.5 exists" in _visible_content(m))
            assert index < reply
            assert not any(m.get("_compressed_summary") is True for m in lineage[:index + 1])

            page = db.get_messages(CHILD, include_compacted=True)
            assert len(_user_rows(page)) == 1
            assert _visible_content(_user_rows(page)[0]) == STORED_TEXT
        finally:
            db.close()


class TestLegacyRowsAlreadyStored:
    def test_content_changed_twin_in_two_slots_folds_in_the_single_session_read(self, tmp_path):
        """The live DB shape, already on disk: same uid and timestamp, contents diverged, two
        display_order slots. The page must fold them even though the display index is complete."""
        db = SessionDB(tmp_path / "state.db")
        try:
            turn = _seed_parent(db)
            live = db.get_messages(SID)[0]
            assert live["message_uid"] == turn["message_uid"]
            db.append_message(SID, "user", "", timestamp=TS,
                              message_uid=turn["message_uid"], display_metadata={"typed_ask": ASK})
            db._execute_write(lambda conn: conn.execute(
                "UPDATE messages SET display_order = id, display_identity = zeroblob(32) "
                "WHERE session_id = ?", (SID,)))
            assert db._read_one(
                "SELECT COUNT(*) FROM messages WHERE session_id = ? AND display_order IS NULL", (SID,))[0] == 0
            assert db._read_one(
                "SELECT COUNT(DISTINCT display_order) FROM messages WHERE session_id = ?", (SID,))[0] == 3

            page = db.get_messages(SID, include_compacted=True)
            users = _user_rows(page)
            assert len(users) == 1
            assert _visible_content(users[0]).startswith(ASK_TEXT)
            assert db.display_message_count(SID) == len(page)
        finally:
            db.close()

    def test_rows_without_uid_keep_the_content_key_fold(self, tmp_path):
        """Legacy rows carry no durable uid; identical role/content/timestamp still folds once."""
        db = SessionDB(tmp_path / "state.db")
        try:
            db.create_session(SID, source="cli")
            db.append_messages_batch(SID, [
                {"role": "user", "content": "same ask", "timestamp": 100.0},
                {"role": "assistant", "content": "same reply", "timestamp": 101.0},
            ])
            db._execute_write(lambda conn: conn.execute(
                "UPDATE messages SET message_uid = NULL WHERE session_id = ?", (SID,)))
            db.append_messages_batch(SID, [
                {"role": "user", "content": "same ask", "timestamp": 100.0},
                {"role": "assistant", "content": "same reply", "timestamp": 101.0},
            ])
            db._execute_write(lambda conn: conn.execute(
                "UPDATE messages SET message_uid = NULL WHERE session_id = ?", (SID,)))
            page = db.get_messages(SID, include_compacted=True)
            assert [m["content"] for m in page] == ["same ask", "same reply"]
        finally:
            db.close()


class TestDurableContentCarry:
    def test_carried_copy_keeps_the_stored_text(self, tmp_path):
        """The loader's lens (sanitize + strip) must not edit the text the user sent."""
        db = SessionDB(tmp_path / "state.db")
        try:
            db.create_session(SID, source="cli")
            db.append_message(SID, "user", "keep me exactly\n")
            stored = db.get_messages(SID)[0]
            carried = {"role": "user", "content": "keep me exactly", "timestamp": stored["timestamp"],
                       "message_uid": stored["message_uid"]}
            _publish(db, carried)
            child_rows = _user_rows(db.get_messages(CHILD))
            assert [m["content"] for m in child_rows] == ["keep me exactly\n"]
        finally:
            db.close()

    def test_a_real_compressor_rewrite_is_kept(self, tmp_path):
        db = SessionDB(tmp_path / "state.db")
        try:
            db.create_session(SID, source="cli")
            db.append_message(SID, "user", "draft one")
            stored = db.get_messages(SID)[0]
            carried = {"role": "user", "content": "draft two", "timestamp": stored["timestamp"],
                       "message_uid": stored["message_uid"]}
            _publish(db, carried)
            assert [m["content"] for m in _user_rows(db.get_messages(CHILD))] == ["draft two"]
        finally:
            db.close()

    def test_a_uid_from_another_session_never_donates_its_text(self, tmp_path):
        """The durable lookup is scoped to the donor session: a carried uid that exists only in
        an unrelated conversation must not borrow that row's text across sessions (and the lookup
        stays on the session-led messages index instead of scanning every session)."""
        db = SessionDB(tmp_path / "state.db")
        try:
            db.create_session("unrelated", source="cli")
            db.append_message("unrelated", "user", "text owned by another conversation")
            foreign = db.get_messages("unrelated")[0]

            db.create_session(SID, source="cli")
            carried = {
                "role": "user", "content": "", "timestamp": TS,
                "message_uid": foreign["message_uid"],
            }
            _publish(db, carried)

            assert [m["content"] for m in _user_rows(db.get_messages(CHILD))] == [""]
        finally:
            db.close()

    def test_a_copy_that_lost_its_image_parts_gets_the_stored_text(self, tmp_path):
        db = SessionDB(tmp_path / "state.db")
        try:
            db.create_session(SID, source="cli")
            turn = _user_turn(db)
            db.append_message(SID, "assistant", "ok", timestamp=TS + 1)
            db._execute_write(lambda conn: conn.execute(
                "UPDATE messages SET content = ? WHERE message_uid = ?", (STORED_TEXT, turn["message_uid"])))
            carried = {
                "role": "user", "timestamp": TS, "message_uid": turn["message_uid"],
                "content": [
                    {"type": "text", "text": ASK_TEXT},
                    {"type": "text", "text": "<memory-context>\n- a recalled note\n</memory-context>\n[Conduit: health data]"},
                ],
                "display_metadata": {"typed_ask": ASK},
            }
            _publish(db, carried)
            assert [m["content"] for m in _user_rows(db.get_messages(CHILD))] == [STORED_TEXT]
        finally:
            db.close()
