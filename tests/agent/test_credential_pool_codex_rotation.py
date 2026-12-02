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


def test_non_codex_rotation_still_reaches_sibling(tmp_path, monkeypatch):
    """A plain API-key provider keeps rotating A -> B; the guard changes nothing there."""
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir(parents=True, exist_ok=True)
    (hermes_home / "auth.json").write_text(
        json.dumps({
            "version": 1,
            "credential_pool": {
                "custom": [
                    {
                        "id": "key-a",
                        "label": "key-a",
                        "auth_type": "api_key",
                        "priority": 0,
                        "source": "manual",
                        "access_token": "sk-a-1234567890",
                        "base_url": "https://api.example.com",
                    },
                    {
                        "id": "key-b",
                        "label": "key-b",
                        "auth_type": "api_key",
                        "priority": 1,
                        "source": "manual",
                        "access_token": "sk-b-1234567890",
                        "base_url": "https://api.example.com",
                    },
                ]
            },
        })
    )
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    from agent.credential_pool import load_pool, STATUS_EXHAUSTED

    pool = load_pool("custom")

    nxt = pool.mark_exhausted_and_rotate(status_code=429, credential_id="key-a")

    assert nxt is not None and nxt.id == "key-b"
    statuses = {entry.id: entry.last_status for entry in pool.entries()}
    assert statuses["key-a"] == STATUS_EXHAUSTED
