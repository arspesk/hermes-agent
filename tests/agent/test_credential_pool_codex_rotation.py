"""Codex rotation must move to a healthy sibling when the quota probe misreads a live 429.

A Codex inference 429 benches the entry, but the throttled usage probe can still report the
window as "not full" — a per-model 429, or a cached reading taken before the inference call.
Selection then hands the very same account back; the no-recovery guard used to re-bench it and
return ``None``, which callers read as "pool empty" and fell back to the profile's next
provider even though a healthy Codex account was still available in the pool.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import replace

import pytest


def _entry(idx: int, *, label: str | None = None, source: str = "device_code") -> dict:
    return {
        "id": f"codex-{idx}",
        "label": label or f"codex-login-{idx}",
        "auth_type": "oauth",
        "priority": idx,
        "source": source,
        "access_token": f"tok-{idx}",
        "refresh_token": f"rf-{idx}",
    }


def _load(tmp_path, monkeypatch, entries: list[dict]):
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir(parents=True, exist_ok=True)
    (hermes_home / "auth.json").write_text(
        json.dumps({"version": 1, "credential_pool": {"openai-codex": entries}})
    )
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    # Never seed from the host's real Codex CLI tokens.
    monkeypatch.setattr("hermes_cli.auth._import_codex_cli_tokens", lambda: None)
    from agent.credential_pool import load_pool

    return load_pool("openai-codex")


def _bench(pool, credential_id: str, *, reset_in: float = 3600.0):
    return pool.mark_exhausted_and_rotate(
        status_code=429,
        error_context={"reason": "usage_limit_reached", "reset_at": time.time() + reset_in},
        credential_id=credential_id,
        failure_reason="rate_limit",
    )


def _bench_401(pool, credential_id: str, *, reason: str | None):
    return pool.mark_exhausted_and_rotate(
        status_code=401,
        error_context={"reason": reason} if reason else None,
        credential_id=credential_id,
        failure_reason="auth_error",
    )


def _adopt_fresher_pair_once(pool, monkeypatch, credential_id: str = "codex-1") -> list[str]:
    """Simulate one auth-store sync adopting a fresher pair for *credential_id* (bench cleared)."""
    calls: list[str] = []

    def _sync(entry):
        if entry.id != credential_id or calls:
            return entry
        calls.append(entry.id)
        revived = replace(
            entry,
            access_token=entry.access_token + "-adopted",
            refresh_token=(entry.refresh_token or "") + "-adopted",
            last_status=None,
            last_status_at=None,
            last_error_code=None,
            last_error_reason=None,
            last_error_message=None,
            last_error_reset_at=None,
        )
        pool._replace_entry(entry, revived)
        return revived

    monkeypatch.setattr(pool, "_sync_entry_from_auth_store", _sync)
    return calls


def _load_custom(tmp_path, monkeypatch):
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir(parents=True, exist_ok=True)
    row = {
        "auth_type": "api_key",
        "source": "manual",
        "base_url": "https://api.example.com",
    }
    (hermes_home / "auth.json").write_text(
        json.dumps({
            "version": 1,
            "credential_pool": {
                "custom": [
                    {"id": "key-a", "label": "key-a", "priority": 0, "access_token": "key-material-a", **row},
                    {"id": "key-b", "label": "key-b", "priority": 1, "access_token": "key-material-b", **row},
                ]
            },
        })
    )
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    from agent.credential_pool import load_pool

    return load_pool("custom")


def test_false_positive_probe_rotates_to_healthy_sibling(tmp_path, monkeypatch, caplog):
    """A 429 on A + a probe that still says "restored" must rotate to B, not give up."""
    pool = _load(
        tmp_path, monkeypatch,
        [
            _entry(1, label="account-a"),
            _entry(2, label="account-b"),
        ],
    )
    # The probe misreads A's window as not full — exactly the false positive in the bug report.
    monkeypatch.setattr(pool, "_codex_quota_restored_upstream", lambda entry: entry.id == "codex-1")
    caplog.set_level(logging.INFO)

    nxt = _bench(pool, "codex-1")

    assert nxt is not None, "rotation gave up while a healthy Codex sibling was available"
    assert nxt.id == "codex-2"
    from agent.credential_pool import STATUS_EXHAUSTED

    a = next(entry for entry in pool.entries() if entry.id == "codex-1")
    assert a.last_status == STATUS_EXHAUSTED, "the failed entry must stay benched"
    assert "rotated to account-b (excluded account-a: probe false-positive)" in caplog.text

    # The restored bench sticks: the next plain selection must not re-admit A on the same
    # cached probe verdict, and must keep serving B.
    following = pool.select()
    assert following is not None and following.id == "codex-2"
    assert next(entry for entry in pool.entries() if entry.id == "codex-1").last_status == STATUS_EXHAUSTED

    # Its real reset still wins over the suppression.
    monkeypatch.setattr(pool, "_codex_quota_restored_upstream", lambda entry: False)
    for entry in pool.entries():
        if entry.id == "codex-1":
            pool._replace_entry(
                entry,
                replace(entry, last_error_reset_at=time.time() - 1),
            )
    recovered = pool.select()
    assert recovered is not None and recovered.id == "codex-1"


def test_false_positive_probe_with_sole_entry_still_returns_none(tmp_path, monkeypatch):
    """With no other account the guard must keep returning None — no same-key retry loop."""
    pool = _load(tmp_path, monkeypatch, [_entry(1, label="only-account")])
    monkeypatch.setattr(pool, "_codex_quota_restored_upstream", lambda entry: True)

    assert _bench(pool, "codex-1") is None

    from agent.credential_pool import STATUS_EXHAUSTED

    entry = pool.entries()[0]
    assert entry.id == "codex-1"
    assert entry.last_status == STATUS_EXHAUSTED

    # A second rotation is still no-recovery, and still does not hand the entry back.
    assert _bench(pool, "codex-1") is None
    assert pool.entries()[0].last_status == STATUS_EXHAUSTED


def test_probe_that_rotates_the_pair_still_excludes_the_entry(tmp_path, monkeypatch, caplog):
    """The real probe refreshes an expired pair before asking; a changed key must not mask it."""
    pool = _load(
        tmp_path, monkeypatch,
        [
            _entry(1, label="account-a"),
            _entry(2, label="account-b"),
        ],
    )

    def _probe(entry):
        if entry.id != "codex-1":
            return False
        # ``_codex_quota_restored_upstream`` refreshes the exhausted entry's pair first.
        pool._adopt(entry, persist=False, access_token=entry.access_token + "-probe")
        return True

    monkeypatch.setattr(pool, "_codex_quota_restored_upstream", _probe)
    caplog.set_level(logging.INFO)

    nxt = _bench(pool, "codex-1")

    assert nxt is not None and nxt.id == "codex-2"
    from agent.credential_pool import STATUS_EXHAUSTED

    a = next(entry for entry in pool.entries() if entry.id == "codex-1")
    assert a.last_status == STATUS_EXHAUSTED
    assert "rotated to account-b (excluded account-a: probe false-positive)" in caplog.text


def test_changed_key_branch_rotates_to_sibling(tmp_path, monkeypatch):
    """Auth-store sync adopting fresher tokens for A must still rotate to B, not return None."""
    pool = _load(
        tmp_path, monkeypatch,
        [
            _entry(1, label="account-a"),
            _entry(2, label="account-b"),
        ],
    )
    monkeypatch.setattr(pool, "_codex_quota_restored_upstream", lambda entry: True)
    calls: list[str] = []

    def _sync(entry):
        """Simulate one auth-store sync adopting a fresher pair for A (bench cleared with it)."""
        if entry.id != "codex-1" or calls:
            return entry
        calls.append(entry.id)
        revived = replace(
            entry,
            access_token=entry.access_token + "-adopted",
            refresh_token=(entry.refresh_token or "") + "-adopted",
            last_status=None,
            last_status_at=None,
            last_error_code=None,
            last_error_reason=None,
            last_error_message=None,
            last_error_reset_at=None,
        )
        pool._replace_entry(entry, revived)
        return revived

    monkeypatch.setattr(pool, "_sync_entry_from_auth_store", _sync)

    nxt = _bench(pool, "codex-1")

    assert nxt is not None, "changed-key no-recovery returned None instead of the sibling"
    assert nxt.id == "codex-2"
    from agent.credential_pool import STATUS_EXHAUSTED

    a = next(entry for entry in pool.entries() if entry.id == "codex-1")
    assert a.last_status == STATUS_EXHAUSTED
    assert a.access_token.endswith("-adopted")

    # The re-benched adopted generation is not handed straight back either.
    following = pool.select()
    assert following is not None and following.id == "codex-2"


@pytest.mark.parametrize("reason", ["token_expired", None], ids=["token_expired", "no-reason"])
def test_changed_key_401_sole_entry_keeps_a_usable(tmp_path, monkeypatch, reason):
    """A 401 belongs to the failed token generation: with no sibling, A must stay usable.

    The auth-store sync adopted a fresher pair for A; benching that pair on the old token's 401
    locks the only Codex account out for the whole 401 TTL for no reason (#120815, review round 1).
    """
    pool = _load(tmp_path, monkeypatch, [_entry(1, label="account-a")])
    monkeypatch.setattr(pool, "_codex_quota_restored_upstream", lambda entry: False)
    _adopt_fresher_pair_once(pool, monkeypatch)

    assert _bench_401(pool, "codex-1", reason=reason) is None  # nothing else to rotate to

    a = pool.entries()[0]
    assert a.access_token.endswith("-adopted")
    assert a.last_status is None, "the adopted pair must not inherit the failed generation's 401"

    # The adopted pair serves the next request instead of the profile falling back off Codex.
    following = pool.select()
    assert following is not None and following.id == "codex-1"


@pytest.mark.parametrize("reason", ["token_expired", None], ids=["token_expired", "no-reason"])
def test_changed_key_401_rotates_to_sibling_without_benching_a(tmp_path, monkeypatch, reason):
    """With a sibling, the 401 still rotates to B — and leaves the adopted pair of A usable."""
    pool = _load(
        tmp_path, monkeypatch,
        [
            _entry(1, label="account-a"),
            _entry(2, label="account-b"),
        ],
    )
    monkeypatch.setattr(pool, "_codex_quota_restored_upstream", lambda entry: False)
    _adopt_fresher_pair_once(pool, monkeypatch)

    nxt = _bench_401(pool, "codex-1", reason=reason)

    assert nxt is not None and nxt.id == "codex-2"
    a = next(entry for entry in pool.entries() if entry.id == "codex-1")
    assert a.access_token.endswith("-adopted")
    assert a.last_status is None, "the adopted pair must not inherit the failed generation's 401"

    # A was only rotated past for this request; it is not benched.
    following = pool.select()
    assert following is not None and following.id == "codex-1"


def test_non_codex_rotation_still_reaches_sibling(tmp_path, monkeypatch):
    """A plain API-key provider keeps rotating A -> B; the guard changes nothing there."""
    from agent.credential_pool import STATUS_EXHAUSTED

    pool = _load_custom(tmp_path, monkeypatch)

    nxt = pool.mark_exhausted_and_rotate(status_code=429, credential_id="key-a")

    assert nxt is not None and nxt.id == "key-b"
    statuses = {entry.id: entry.last_status for entry in pool.entries()}
    assert statuses["key-a"] == STATUS_EXHAUSTED


def test_non_codex_guard_rotates_past_the_returned_entry(tmp_path, monkeypatch):
    """The no-recovery guard is provider-agnostic: same entry back in -> sibling, not None.

    A retry-after that has already elapsed is cleared by the selection pass, so it hands the
    just-benched key straight back. The guard must rotate past it instead of reporting the pool
    empty (review round 1, nit 1).
    """
    from agent.credential_pool import STATUS_EXHAUSTED

    pool = _load_custom(tmp_path, monkeypatch)

    nxt = pool.mark_exhausted_and_rotate(
        status_code=429,
        error_context={"reset_at": time.time() - 1},
        credential_id="key-a",
    )

    assert nxt is not None, "the guard gave up while an API-key sibling was available"
    assert nxt.id == "key-b"
    statuses = {entry.id: entry.last_status for entry in pool.entries()}
    assert statuses["key-a"] == STATUS_EXHAUSTED
