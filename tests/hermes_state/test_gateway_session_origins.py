"""LOCAL PATCH 2026-10-15 (channel-directory-narrow-read): the channel-directory refresh reads
routing columns only. ``list_gateway_session_origins`` must return the same rows, in the same
order, as ``list_gateway_sessions(active_only=False)`` — just without the heavy columns."""

from unittest.mock import patch

import pytest

from hermes_state import SessionDB

ROUTING = ("origin_json", "chat_id", "thread_id", "display_name", "chat_type", "last_active")


@pytest.fixture()
def db(tmp_path):
    session_db = SessionDB(db_path=tmp_path / "test_state.db")
    yield session_db
    session_db.close()


def _seed(db):
    rows = [
        # (id, source, session_key, chat_id, chat_type, started_at, activity, ended)
        ("d1-old", "discord", "agent:main:discord:group:c1", "c1", "group", 1_700_000_000.0, 1_700_000_050.0, True),
        ("d1-new", "discord", "agent:main:discord:group:c1", "c1", "group", 1_700_000_100.0, 1_700_000_900.0, False),
        ("d2", "discord", "agent:main:discord:dm:c2", "c2", "dm", 1_700_000_200.0, 1_700_000_300.0, True),
        ("d3", "Discord", "agent:main:discord:thread:c3", "c3", "thread", 1_700_000_400.0, None, False),
        ("t1", "telegram", "agent:main:telegram:dm:t1", "t1", "dm", 1_700_000_500.0, 1_700_000_600.0, False),
        ("cli", "cli", None, None, None, 1_700_000_700.0, 1_700_000_800.0, False),
    ]
    for sid, source, key, chat_id, chat_type, started, activity, ended in rows:
        db.create_session(sid, source, session_key=key, chat_id=chat_id, chat_type=chat_type,
                          system_prompt="X" * 50_000)
        with db._lock:
            db._conn.execute("UPDATE sessions SET started_at=?, last_activity_at=?, ended_at=?, "
                             "origin_json=?, display_name=? WHERE id=?",
                             (started, activity, started + 1 if ended else None,
                              None if sid == "d2" else f'{{"chat_id": "{chat_id}", "platform": "{source.lower()}"}}',
                              f"name-{sid}", sid))
            db._conn.commit()


@pytest.mark.parametrize("platform", ["discord", "telegram", None])
def test_origins_match_full_rows_in_order(db, platform):
    _seed(db)
    full = db.list_gateway_sessions(platform=platform, active_only=False)
    narrow = db.list_gateway_session_origins(platform=platform)
    assert [{k: r.get(k) for k in ROUTING} for r in full] == narrow
    assert all(set(r) == set(ROUTING) for r in narrow)
    if platform == "discord":
        # newest row per key only, case-insensitive source, ended rows included; c3 has no
        # heartbeat so it ranks by started_at (…400), above c2's heartbeat (…300)
        assert [r["chat_id"] for r in narrow] == ["c1", "c3", "c2"]


def test_channel_directory_uses_the_narrow_reader(db):
    from gateway import channel_directory

    _seed(db)
    with patch("hermes_state_registry.acquire", return_value=db), \
         patch("hermes_state_registry.release_or_close"), \
         patch.object(db, "list_gateway_sessions", side_effect=AssertionError("full rows read")):
        entries = channel_directory._build_from_sessions_db("discord")
    assert {e["id"] for e in entries} >= {"c1", "c2", "c3"}


def test_channel_directory_falls_back_without_the_narrow_reader(db):
    from gateway import channel_directory

    class Legacy:
        def list_gateway_sessions(self, **kwargs):
            assert kwargs == {"platform": "discord", "active_only": False}
            return [{"origin_json": None, "chat_id": "c9", "thread_id": None, "display_name": "n", "chat_type": "dm"}]

    with patch("hermes_state_registry.acquire", return_value=Legacy()), \
         patch("hermes_state_registry.release_or_close"):
        entries = channel_directory._build_from_sessions_db("discord")
    assert [e["id"] for e in entries] == ["c9"]
