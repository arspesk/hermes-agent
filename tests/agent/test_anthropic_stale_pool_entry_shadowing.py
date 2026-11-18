"""clawbro-local 2026-10-05 regression: a stale higher-priority Anthropic pool
entry must not shadow a healthy (just-refreshed) lower-priority entry.

Incident: auth pool order was oauth-1 (no token) -> oauth-2 (token expired
days earlier, refresh token dead) -> finturf-team (healthy). On a 401 the
pool-recovery path refreshed finturf-team and swapped it in, but the next
request re-resolved via ``resolve_anthropic_token()`` -> first entry with ANY
token -> oauth-2's dead token. 401 x3 -> fallback to another provider.
"""

import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional
from unittest.mock import patch

import pytest

import agent.anthropic_credentials as ac


@dataclass
class _E:
    id: str
    access_token: Optional[str]
    expires_at_ms: Optional[int]
    auth_type: str = "oauth"
    source: str = "manual:hermes_pkce"
    refresh_token: Optional[str] = "rt"
    runtime_api_key: Optional[str] = None


class _Pool:
    def __init__(self, entries):
        self._entries = list(entries)

    def _available_entries(self, clear_expired=False, refresh=False):
        return list(self._entries), []

    def entries(self):
        return list(self._entries)


def _now_ms():
    return int(time.time() * 1000)


@pytest.fixture
def incident_pool():
    return _Pool([
        _E("oauth1", None, _now_ms() - 30 * 86400_000, refresh_token=None),
        _E("oauth2", "sk-ant-oat01-DEAD", _now_ms() - 4 * 86400_000),
        _E("finturf", "sk-ant-oat01-FRESH", _now_ms() + 8 * 3600_000),
    ])


def _resolve_with(pool):
    with patch("agent.credential_pool.load_pool", lambda provider: pool), \
         patch.object(ac, "is_rotation_consumed_uncommitted", lambda *a, **k: False):
        return ac._resolve_anthropic_pool_token()


def test_expired_higher_priority_entry_is_skipped(incident_pool):
    assert _resolve_with(incident_pool) == "sk-ant-oat01-FRESH"


def test_entry_without_expiry_is_still_returned():
    pool = _Pool([_E("noexp", "sk-ant-oat01-NOEXP", None)])
    assert _resolve_with(pool) == "sk-ant-oat01-NOEXP"


def test_all_expired_returns_none():
    pool = _Pool([_E("a", "sk-ant-oat01-A", _now_ms() - 1000)])
    assert _resolve_with(pool) is None


def _fake_agent(pool, entry_id, current_key):
    from run_agent import AIAgent

    agent = AIAgent.__new__(AIAgent)
    agent.api_mode = "anthropic_messages"
    agent.provider = "anthropic"
    agent.model = "claude-opus-5-5"
    agent._anthropic_base_url = "https://api.anthropic.com"
    agent._anthropic_api_key = current_key
    agent._credential_pool = pool
    agent._credential_pool_entry_id = entry_id
    swapped = []
    agent._swap_credential = lambda e: swapped.append(e.id)
    return agent, swapped


def test_leased_agent_never_reresolves_to_other_entry(incident_pool):
    """The exact 10:41 replay: agent leased to the just-refreshed entry."""
    agent, swapped = _fake_agent(incident_pool, "finturf", "sk-ant-oat01-FRESH")

    class _C:
        def close(self):
            pass

    agent._anthropic_client = _C()
    # Old behaviour: resolver returns the higher-priority DEAD token and the
    # agent rebuilds its client on it. Simulate that resolver output exactly.
    with patch("agent.anthropic_credentials.resolve_anthropic_token",
               return_value="sk-ant-oat01-DEAD"), \
         patch("agent.anthropic_adapter.build_anthropic_client",
               return_value=_C()), \
         patch("run_agent.get_provider_request_timeout", return_value=60, create=True):
        assert agent._try_refresh_anthropic_client_credentials() is False
    assert swapped == []
    assert agent._anthropic_api_key == "sk-ant-oat01-FRESH"


def test_leased_agent_picks_up_peer_rotation_of_same_entry(incident_pool):
    agent, swapped = _fake_agent(incident_pool, "finturf", "sk-ant-oat01-OLDFINTURF")
    assert agent._try_refresh_anthropic_client_credentials() is True
    assert swapped == ["finturf"]


def test_unleased_agent_keeps_legacy_resolve_path():
    agent, swapped = _fake_agent(None, None, "sk-ant-oat01-X")
    with patch("agent.anthropic_credentials.resolve_anthropic_token", return_value="sk-ant-oat01-X"):
        assert agent._try_refresh_anthropic_client_credentials() is False
    assert swapped == []
