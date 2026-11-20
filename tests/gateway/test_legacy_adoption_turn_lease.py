"""Opening a pre-authority chat while another backend runs a turn on it is a typed refusal, not a crash.

Live receipt (2026-11-19 21:48:59, the Mini): a Desktop connected over SSH ran chat ce9bcc on its own
legacy backend. Its turn had begun on the chat compression replaced (5e1bb7), so the active-session
registry did not name ce9bcc; only the transcript's turn lease did. The Mini's Desktop opened ce9bcc on
the gateway, adoption hit that lease in ``require_idle``, and the raw ``SessionTurnLeaseLostError``
escaped ``session.resume`` three times as "Resume failed: internal error".
"""
from types import SimpleNamespace

import pytest


@pytest.mark.asyncio
async def test_adopting_a_chat_whose_turn_another_backend_runs_is_refused_until_it_ends(tmp_path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    from gateway.session_local_migration import resolve_local_target
    from hermes_state_runtime import RuntimeStoreError

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': []}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    db = store._db
    db.create_session('busy-legacy', source='desktop', model='old', cwd=str(tmp_path))
    db.append_message('busy-legacy', role='user', content='please check the logs')
    runner = SimpleNamespace(session_store=store, _session_db=db, adapters={}, _draining=False)
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='first')
    native = SessionActor('native', str(tmp_path), frozenset({'session:read', 'session:create'}), 'socket')
    authority._native_legacy_transports = {native.transport_id: native}

    # The other backend's turn: a transcript lease, and no registry entry for this id.
    assert db.try_acquire_session_turn_lease('busy-legacy', 'ssh-backend-turn')
    try:
        with pytest.raises(RuntimeStoreError) as refused:
            resolve_local_target(authority, native, 'busy-legacy')
        assert refused.value.reason == 'runtime_coordination_required'
        with db._read_ctx() as conn:
            assert not conn.execute("SELECT 1 FROM state_meta WHERE key LIKE 'gateway.local_policy.v1:%'").fetchall()
        assert db.get_session('busy-legacy')['chat_id'] is None
    finally:
        db.release_session_turn_lease('busy-legacy', 'ssh-backend-turn')

    # The turn ended: the same open adopts it.
    ref = resolve_local_target(authority, native, 'busy-legacy')
    assert ref.session_id == 'busy-legacy'
    assert db.get_session('busy-legacy')['chat_id'] == 'busy-legacy'


@pytest.mark.asyncio
async def test_adopting_a_chat_mid_compression_is_a_busy_refusal(tmp_path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    from gateway.session_local_migration import resolve_local_target
    from hermes_state_runtime import RuntimeStoreError

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': []}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    db = store._db
    db.create_session('compressing-legacy', source='desktop', model='old', cwd=str(tmp_path))
    runner = SimpleNamespace(session_store=store, _session_db=db, adapters={}, _draining=False)
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='first')
    native = SessionActor('native', str(tmp_path), frozenset({'session:read', 'session:create'}), 'socket')
    authority._native_legacy_transports = {native.transport_id: native}

    assert db.try_acquire_compression_lock('compressing-legacy', 'ssh-backend-compress')
    try:
        with pytest.raises(RuntimeStoreError) as refused:
            resolve_local_target(authority, native, 'compressing-legacy')
        assert (refused.value.reason, refused.value.field) == ('session_busy', 'compression')
    finally:
        db.release_compression_lock('compressing-legacy', 'ssh-backend-compress')
