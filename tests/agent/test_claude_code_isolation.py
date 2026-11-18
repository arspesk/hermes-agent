"""Hermes must never refresh or write Claude Code's Anthropic login.

Hermes and the Claude Code CLI can hold the same Anthropic OAuth refresh-token
family, and Anthropic refresh tokens are single-use. When Hermes refreshed an
expired borrowed Claude Code token, it spent the refresh token and wrote the
rotated pair only to ``~/.claude/.credentials.json``. On macOS Claude Code
reads its Keychain copy, which still held the spent token, so Claude Code's
next refresh failed and it logged the user out.

The contract asserted here:

* Claude Code's stores (file + Keychain) stay byte-identical across every
  Hermes resolution / refresh entry point, and its refresh token is never
  POSTed.
* A Hermes-owned pool credential (``manual:hermes_pkce`` from
  ``hermes auth add anthropic``) beats a borrowed Claude Code login.
* ``auth.adopt_external_logins: false`` means Claude Code's stores are never
  read at all, and Hermes still works on its own credential.
* Hermes's own refresh still rotates and persists to ``auth.json`` only.

Everything runs against a temp ``HERMES_HOME`` and a temp ``HOME``. The
Keychain reader and the token endpoint are mocked, and any real network or
``security`` call fails the test.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

import hermes_yaml as yaml

import agent
from agent import anthropic_adapter
from agent import anthropic_credentials as AC
from agent.credential_sources import adopt_external_logins_enabled
from agent.credential_pool import (
    AUTH_TYPE_OAUTH,
    EXTERNAL_LOGIN_UNAVAILABLE_REASON,
    STATUS_EXHAUSTED,
    PooledCredential,
    load_pool,
)

# Synthetic, non-functional token material.
CC_ACCESS = "sk-ant-oat01-claude-code-access"
CC_REFRESH = "sk-ant-ort01-claude-code-refresh"
CC_ACCESS_NEW = "sk-ant-oat01-claude-code-refreshed-by-claude"
CC_REFRESH_NEW = "sk-ant-ort01-claude-code-refreshed-by-claude"
KC_ACCESS = "sk-ant-oat01-keychain-access"
KC_REFRESH = "sk-ant-ort01-keychain-refresh"
OWN_ACCESS = "sk-ant-oat01-hermes-own-access"
OWN_REFRESH = "sk-ant-ort01-hermes-own-refresh"
OWN_ACCESS_ROTATED = "sk-ant-oat01-hermes-own-rotated"
OWN_REFRESH_ROTATED = "sk-ant-ort01-hermes-own-rotated"

CLAUDE_REFRESH_TOKENS = {CC_REFRESH, CC_REFRESH_NEW, KC_REFRESH}


def _ms(offset_seconds: float) -> int:
    return int((time.time() + offset_seconds) * 1000)


EXPIRED_MS = 1_000


def _cc_blob(access: str, refresh: str, expires_at: int) -> bytes:
    return json.dumps(
        {
            "claudeAiOauth": {
                "accessToken": access,
                "refreshToken": refresh,
                "expiresAt": expires_at,
                "scopes": ["user:inference", "user:profile"],
            }
        },
        indent=2,
    ).encode("utf-8")


class FakeKeychain:
    """Byte-level stand-in for the ``Claude Code-credentials`` Keychain item."""

    def __init__(self) -> None:
        self.blob: bytes | None = None
        self.reads = 0

    def read(self):
        self.reads += 1
        if self.blob is None:
            return None
        oauth = json.loads(self.blob)["claudeAiOauth"]
        return {
            "accessToken": oauth["accessToken"],
            "refreshToken": oauth["refreshToken"],
            "expiresAt": oauth["expiresAt"],
            "source": "macos_keychain",
        }


class RefreshRecorder:
    """Mock ``refresh_anthropic_oauth_pure``: rotates Hermes-owned tokens only."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, bool]] = []

    def __call__(self, refresh_token: str, *, use_json: bool = False):
        self.calls.append((refresh_token, use_json))
        if refresh_token in CLAUDE_REFRESH_TOKENS:
            pytest.fail(f"Hermes POSTed Claude Code's refresh token {refresh_token!r}")
        return {
            "access_token": OWN_ACCESS_ROTATED,
            "refresh_token": OWN_REFRESH_ROTATED,
            "expires_at_ms": _ms(3600),
        }


@pytest.fixture(autouse=True)
def _clean_spent_registry():
    AC._SPENT_ROTATION_FINGERPRINTS.clear()
    yield
    AC._SPENT_ROTATION_FINGERPRINTS.clear()


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Temp HOME + HERMES_HOME, mocked Keychain and token endpoint, no network."""
    home = tmp_path / "home"
    home.mkdir()
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    for var in ("ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    (hermes_home / "auth.json").write_text(
        json.dumps({"version": 1, "providers": {}}), encoding="utf-8"
    )
    (hermes_home / "config.yaml").write_text(
        yaml.safe_dump({"model": {"provider": "anthropic"}}), encoding="utf-8"
    )

    keychain = FakeKeychain()
    monkeypatch.setattr(AC, "_read_claude_code_credentials_from_keychain", keychain.read)

    refresh = RefreshRecorder()
    monkeypatch.setattr(AC, "refresh_anthropic_oauth_pure", refresh)

    def _no_subprocess(*args, **kwargs):
        pytest.fail(f"unexpected subprocess (Keychain/security?) call: {args!r}")

    monkeypatch.setattr(AC.subprocess, "run", _no_subprocess)

    def _no_network(*args, **kwargs):
        pytest.fail("unexpected network call")

    monkeypatch.setattr("urllib.request.urlopen", _no_network)

    class Env:
        pass

    e = Env()
    e.home = home
    e.hermes_home = hermes_home
    e.keychain = keychain
    e.refresh = refresh
    e.cc_path = home / ".claude" / ".credentials.json"
    return e


def _write_config(env, **extra) -> None:
    cfg = {"model": {"provider": "anthropic"}, **extra}
    (env.hermes_home / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")


def _set_claude_code(env, *, expires_at: int, access=CC_ACCESS, refresh=CC_REFRESH,
                     keychain_expires_at: int | None = None) -> None:
    env.cc_path.parent.mkdir(parents=True, exist_ok=True)
    env.cc_path.write_bytes(_cc_blob(access, refresh, expires_at))
    env.keychain.blob = _cc_blob(
        KC_ACCESS, KC_REFRESH,
        expires_at if keychain_expires_at is None else keychain_expires_at,
    )


def _snapshot(env):
    return (
        env.cc_path.read_bytes() if env.cc_path.exists() else None,
        env.keychain.blob,
        sorted(p.name for p in env.cc_path.parent.iterdir()) if env.cc_path.parent.exists() else [],
    )


def _add_owned(*, expires_at: int, label: str = "finturf-team") -> None:
    """Exactly what ``hermes auth add anthropic --type oauth`` persists."""
    pool = load_pool("anthropic")
    pool.add_entry(
        PooledCredential(
            provider="anthropic",
            id="own001",
            label=label,
            auth_type=AUTH_TYPE_OAUTH,
            priority=0,
            source="manual:hermes_pkce",
            access_token=OWN_ACCESS,
            refresh_token=OWN_REFRESH,
            expires_at_ms=expires_at,
            base_url="https://api.anthropic.com",
        )
    )


def _persisted_rows(env) -> list[dict]:
    store = json.loads((env.hermes_home / "auth.json").read_text(encoding="utf-8"))
    return list((store.get("credential_pool") or {}).get("anthropic") or [])


def test_runs_against_this_checkout():
    """The venv's editable install points at the live tree; PYTHONPATH must win."""
    here = Path(__file__).resolve().parents[2]
    assert Path(agent.__file__).resolve().is_relative_to(here)


# 1 ──────────────────────────────────────────────────────────────────────────
def test_expired_borrowed_and_valid_owned_returns_owned_without_refresh(env):
    _set_claude_code(env, expires_at=EXPIRED_MS)
    _add_owned(expires_at=_ms(3600))
    before = _snapshot(env)

    assert AC.resolve_anthropic_token() == OWN_ACCESS
    assert env.refresh.calls == []
    assert _snapshot(env) == before


# 2 ──────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("strategy", ["fill_first", "round_robin", "random", "least_used"])
def test_fresh_borrowed_and_valid_owned_owned_wins(env, strategy):
    _write_config(env, credential_pool_strategies={"anthropic": strategy})
    _set_claude_code(env, expires_at=_ms(3600))
    _add_owned(expires_at=_ms(3600))
    before = _snapshot(env)

    assert AC.resolve_anthropic_token() == OWN_ACCESS
    pool = load_pool("anthropic")
    assert {e.source for e in pool.entries()} >= {"claude_code", "manual:hermes_pkce"}
    for _ in range(4):  # rotation strategies must never land on the borrowed row
        assert pool.select().source == "manual:hermes_pkce"
    assert pool.peek().source == "manual:hermes_pkce"
    assert env.refresh.calls == []
    assert _snapshot(env) == before


def test_borrowed_login_still_used_read_only_when_no_owned_credential(env):
    """Default behaviour stays compatible: a valid Claude Code login is borrowed."""
    _set_claude_code(env, expires_at=_ms(3600), keychain_expires_at=_ms(1800))
    before = _snapshot(env)

    assert AC.resolve_anthropic_token() == CC_ACCESS  # later expiresAt wins
    assert load_pool("anthropic").select().source == "claude_code"
    assert env.refresh.calls == []
    assert _snapshot(env) == before


def test_explicit_env_credentials_keep_priority(env, monkeypatch):
    _set_claude_code(env, expires_at=EXPIRED_MS)
    _add_owned(expires_at=_ms(3600))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-explicit")
    assert AC.resolve_anthropic_token() == "sk-ant-api03-explicit"
    monkeypatch.setenv("ANTHROPIC_TOKEN", "sk-ant-oat01-explicit-env")
    assert AC.resolve_anthropic_token() == "sk-ant-oat01-explicit-env"
    assert env.refresh.calls == []


# 3 ──────────────────────────────────────────────────────────────────────────
def test_only_expired_borrowed_is_unavailable(env):
    _set_claude_code(env, expires_at=EXPIRED_MS)
    before = _snapshot(env)

    assert AC.resolve_anthropic_token() is None
    assert AC._refresh_oauth_token(AC.read_claude_code_credentials()) is None
    assert load_pool("anthropic").select() is None
    assert env.refresh.calls == []
    assert _snapshot(env) == before


# 4 ──────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("force", [False, True])
def test_claude_code_pool_entry_refresh_is_never_posted(env, force):
    _set_claude_code(env, expires_at=EXPIRED_MS)
    pool = load_pool("anthropic")
    (entry,) = [e for e in pool.entries() if e.source == "claude_code"]
    before = _snapshot(env)

    assert pool._refresh_entry(entry, force=force) is None
    # Even a direct call into the implementation must not POST.
    assert pool._refresh_entry_impl(entry, force=force) is None

    assert env.refresh.calls == []
    assert _snapshot(env) == before
    (marked,) = [e for e in pool.entries() if e.source == "claude_code"]
    assert marked.last_status == STATUS_EXHAUSTED
    assert marked.last_error_reason == EXTERNAL_LOGIN_UNAVAILABLE_REASON
    assert pool.select() is None


def test_rejected_claude_code_token_marks_entry_unavailable(env):
    """A 401 on a still-unexpired borrowed token: no refresh, row parked."""
    _set_claude_code(env, expires_at=_ms(3600))
    pool = load_pool("anthropic")
    assert pool.select().source == "claude_code"
    before = _snapshot(env)

    assert pool.try_refresh_current() is None
    assert env.refresh.calls == []
    assert _snapshot(env) == before
    (marked,) = [e for e in pool.entries() if e.source == "claude_code"]
    assert marked.last_status == STATUS_EXHAUSTED


def test_parked_claude_code_entry_recovers_when_claude_code_refreshes(env):
    _set_claude_code(env, expires_at=EXPIRED_MS)
    pool = load_pool("anthropic")
    assert pool.select() is None  # parked, nothing posted

    # Claude Code refreshes its own login (both stores, as Claude Code does).
    _set_claude_code(
        env, expires_at=_ms(3600), access=CC_ACCESS_NEW, refresh=CC_REFRESH_NEW,
        keychain_expires_at=EXPIRED_MS,
    )
    before = _snapshot(env)
    selected = pool.select()
    assert selected is not None and selected.access_token == CC_ACCESS_NEW
    assert env.refresh.calls == []
    assert _snapshot(env) == before


# 5 ──────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("adopt", [True, False])
def test_owned_hermes_pkce_refreshes_into_auth_json_only(env, adopt):
    _write_config(env, auth={"adopt_external_logins": adopt})
    _set_claude_code(env, expires_at=EXPIRED_MS)
    _add_owned(expires_at=EXPIRED_MS)
    before = _snapshot(env)

    selected = load_pool("anthropic").select()

    assert selected is not None
    assert selected.source == "manual:hermes_pkce"
    assert selected.access_token == OWN_ACCESS_ROTATED
    # One refresh, of Hermes's own token, JSON-encoded like the PKCE login
    # (run_hermes_oauth_login_pure) that minted it.
    assert env.refresh.calls == [(OWN_REFRESH, True)]
    (row,) = [r for r in _persisted_rows(env) if r.get("source") == "manual:hermes_pkce"]
    assert row["access_token"] == OWN_ACCESS_ROTATED
    assert row["refresh_token"] == OWN_REFRESH_ROTATED
    # manual:hermes_pkce is pool-owned: no singleton file is created for it.
    assert not (env.hermes_home / ".anthropic_oauth.json").exists()
    assert _snapshot(env) == before
    # A fresh load sees the rotated pair and resolves to it.
    assert AC.resolve_anthropic_token() == OWN_ACCESS_ROTATED
    assert len(env.refresh.calls) == 1


def test_auxiliary_refresh_uses_owned_credential_only(env):
    from agent.auxiliary_client import _refresh_provider_credentials

    _set_claude_code(env, expires_at=EXPIRED_MS)
    _add_owned(expires_at=_ms(3600))
    before = _snapshot(env)

    assert _refresh_provider_credentials("anthropic") is True
    assert env.refresh.calls == [(OWN_REFRESH, True)]
    assert _snapshot(env) == before


def test_auxiliary_refresh_with_only_borrowed_login_does_not_post(env):
    from agent.auxiliary_client import _refresh_provider_credentials

    _set_claude_code(env, expires_at=EXPIRED_MS)
    before = _snapshot(env)

    assert _refresh_provider_credentials("anthropic") is False
    assert env.refresh.calls == []
    assert _snapshot(env) == before


# 6 ──────────────────────────────────────────────────────────────────────────
def test_adopt_external_logins_false_never_reads_claude_code(env, monkeypatch):
    _write_config(env, auth={"adopt_external_logins": False})
    _set_claude_code(env, expires_at=_ms(3600))

    def _forbidden(*_a, **_kw):
        pytest.fail("Claude Code credentials were read with adopt_external_logins: false")

    monkeypatch.setattr(AC, "_read_claude_code_credentials_from_keychain", _forbidden)
    monkeypatch.setattr(AC, "_read_claude_code_credentials_from_file", _forbidden)

    assert adopt_external_logins_enabled() is False
    assert AC.read_claude_code_credentials() is None
    assert AC.resolve_anthropic_token() is None
    assert load_pool("anthropic").select() is None

    _add_owned(expires_at=_ms(3600))
    assert AC.resolve_anthropic_token() == OWN_ACCESS
    pool = load_pool("anthropic")
    assert [e.source for e in pool.entries()] == ["manual:hermes_pkce"]
    assert pool.select().access_token == OWN_ACCESS
    assert env.refresh.calls == []


def test_adopt_false_prunes_previously_seeded_claude_code_row(env):
    _set_claude_code(env, expires_at=_ms(3600))
    assert any(e.source == "claude_code" for e in load_pool("anthropic").entries())

    _write_config(env, auth={"adopt_external_logins": False})
    assert not any(e.source == "claude_code" for e in load_pool("anthropic").entries())
    assert not any(r.get("source") == "claude_code" for r in _persisted_rows(env))


def test_adopt_external_logins_defaults_true(env):
    from hermes_cli.config import load_config

    assert load_config()["auth"]["adopt_external_logins"] is True
    assert adopt_external_logins_enabled() is True


# 7 ──────────────────────────────────────────────────────────────────────────
def test_claude_code_writer_no_longer_exists():
    """The only function that wrote Claude Code's store is gone, not gated."""
    assert not hasattr(AC, "_write_claude_code_credentials")
    assert not hasattr(anthropic_adapter, "_write_claude_code_credentials")


def _entry_resolve(env):
    AC.resolve_anthropic_token()


def _entry_refresh_oauth_token(env):
    AC._refresh_oauth_token({"accessToken": CC_ACCESS, "refreshToken": CC_REFRESH})


def _entry_pool_select(env):
    load_pool("anthropic").select()


def _entry_pool_try_refresh_current(env):
    pool = load_pool("anthropic")
    pool.select()
    pool.try_refresh_current()


def _entry_pool_try_refresh_matching(env):
    load_pool("anthropic").try_refresh_matching(api_key_hint=KC_ACCESS)


def _entry_aux_refresh(env):
    from agent.auxiliary_client import _refresh_provider_credentials

    _refresh_provider_credentials("anthropic")


def _entry_runtime_provider(env):
    from hermes_cli.auth import AuthError
    from hermes_cli.runtime_provider import resolve_runtime_provider

    try:
        resolve_runtime_provider(requested="anthropic")
    except AuthError:
        pass


@pytest.mark.parametrize(
    "entry_point",
    [
        _entry_resolve,
        _entry_refresh_oauth_token,
        _entry_pool_select,
        _entry_pool_try_refresh_current,
        _entry_pool_try_refresh_matching,
        _entry_aux_refresh,
        _entry_runtime_provider,
    ],
    ids=lambda f: f.__name__.removeprefix("_entry_"),
)
@pytest.mark.parametrize("with_owned", [False, True])
def test_no_refresh_path_touches_claude_code(env, entry_point, with_owned):
    """Behavioural guard over every Hermes refresh/resolve entry point."""
    _set_claude_code(env, expires_at=EXPIRED_MS)
    if with_owned:
        _add_owned(expires_at=EXPIRED_MS)
    before = _snapshot(env)

    entry_point(env)

    assert _snapshot(env) == before
    assert all(token not in CLAUDE_REFRESH_TOKENS for token, _ in env.refresh.calls)
