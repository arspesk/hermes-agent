"""A Codex quota probe must not lift the bench a live 429 wrote when rotation picks a sibling.

``mark_exhausted_and_rotate`` benches the failed entry and then selects again with
``clear_expired=True``; the throttled quota probe can report the window as "restored" and clear
that bench in the same pass. The no-recovery guard in ``_rotate_past_failed_entry`` only runs
when selection hands the failed entry itself back, so when the strategy picks a sibling instead
(``round_robin``/``least_used``, or the failed entry is not top priority under ``fill_first``)
the lifted bench stuck: A came out of the rotation ``ok`` and the next selection that preferred
it spent one more request on the 429.

Card t_03cb42fd, follow-up from the t_f6c55fa3 review rounds. Fail-first base: 2de78e6b0f.
"""

from __future__ import annotations

import json
import time

from hermes_cli.auth_codex import CODEX_QUOTA_PROBE_MIN_INTERVAL_SECONDS


def _entry(idx: int, *, priority: int, label: str | None = None) -> dict:
    return {
        "id": f"codex-{idx}",
        "label": label or f"codex-login-{idx}",
        "auth_type": "oauth",
        "priority": priority,
        "source": "device_code",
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
    """A live Codex 429 with an hour-long reset window, the way the inference client reports it."""
    return pool.mark_exhausted_and_rotate(
        status_code=429,
        error_context={"reason": "usage_limit_reached", "reset_at": time.time() + reset_in},
        credential_id=credential_id,
        failure_reason="rate_limit",
    )


def _least_used(pool) -> None:
    """The strategy from the bug report: it picks the sibling, then prefers the benched entry."""
    from agent.credential_pool import STRATEGY_LEAST_USED

    pool._strategy = STRATEGY_LEAST_USED


def test_probe_lifted_bench_survives_a_sibling_rotation(tmp_path, monkeypatch, caplog):
    """A (priority 5, never used) + B (priority 2): B serves the retry, A must stay benched.

    The strategy picks B during the rotation, so ``_rotate_past_failed_entry`` never runs; the
    probe's cached "restored" reading had already cleared A's bench. The very next selection
    prefers A (fewest requests), which is a second request into the same 429.
    """
    from agent.credential_pool import STATUS_EXHAUSTED

    pool = _load(
        tmp_path, monkeypatch,
        [
            _entry(1, priority=5, label="account-a"),
            _entry(2, priority=2, label="account-b"),
        ],
    )
    _least_used(pool)
    # The probe misreads A's window as reopened — the false positive from the bug report.
    monkeypatch.setattr(pool, "_codex_quota_restored_upstream", lambda entry: entry.id == "codex-1")
    caplog.set_level("WARNING")

    rotated = _bench(pool, "codex-1")

    assert rotated is not None and rotated.id == "codex-2"
    a = next(entry for entry in pool.entries() if entry.id == "codex-1")
    assert a.last_status == STATUS_EXHAUSTED, "the probe lifted the bench the live 429 just wrote"
    assert "account-a" in caplog.text and "probe" in caplog.text.lower()

    # Within the probe interval the restored bench is held: A is skipped and B keeps serving.
    following = pool.select()
    assert following is not None and following.id == "codex-2"
    assert next(e for e in pool.entries() if e.id == "codex-1").last_status == STATUS_EXHAUSTED

    # The retry landed on B's key, never on the account the 429 came from.
    assert rotated.runtime_api_key != a.runtime_api_key


def test_probe_false_positive_with_a_sole_entry_still_returns_none(tmp_path, monkeypatch):
    """With no sibling the rotation must still report no-recovery and leave A benched."""
    from agent.credential_pool import STATUS_EXHAUSTED

    pool = _load(tmp_path, monkeypatch, [_entry(1, priority=0, label="only-account")])
    monkeypatch.setattr(pool, "_codex_quota_restored_upstream", lambda entry: True)

    assert _bench(pool, "codex-1") is None

    entry = pool.entries()[0]
    assert entry.id == "codex-1"
    assert entry.last_status == STATUS_EXHAUSTED

    # A second rotation is still no-recovery, and still does not hand the entry back.
    assert _bench(pool, "codex-1") is None
    assert pool.entries()[0].last_status == STATUS_EXHAUSTED


def test_a_fresh_probe_reading_after_the_interval_still_recovers_the_entry(tmp_path, monkeypatch):
    """The hold is one probe interval, not a permanent bench: a later reading is honoured.

    The probe stub reports A restored every time, so the bench written by the 429 is restored
    and held. Once ``CODEX_QUOTA_PROBE_MIN_INTERVAL_SECONDS`` has elapsed, selection must ask the
    probe again (a FRESH reading, not the cached verdict) and let A serve.
    """
    from agent.credential_pool import STATUS_EXHAUSTED
    import agent.credential_pool_selection as selection_mod

    pool = _load(
        tmp_path, monkeypatch,
        [
            _entry(1, priority=5, label="account-a"),
            _entry(2, priority=2, label="account-b"),
        ],
    )
    _least_used(pool)
    readings: list[str] = []

    def _probe(entry):
        readings.append(entry.id)
        return entry.id == "codex-1"

    monkeypatch.setattr(pool, "_codex_quota_restored_upstream", _probe)

    rotated = _bench(pool, "codex-1")

    assert rotated is not None and rotated.id == "codex-2"
    assert next(e for e in pool.entries() if e.id == "codex-1").last_status == STATUS_EXHAUSTED
    assert readings == ["codex-1"], "the bench pass read the probe once"

    # Advance past the probe interval. ``time`` is patched at the module the hold compares
    # against, so the comparison and ``_available_entries`` agree on "now".
    later = time.time() + CODEX_QUOTA_PROBE_MIN_INTERVAL_SECONDS + 1
    monkeypatch.setattr(selection_mod.time, "time", lambda: later)

    recovered = pool.select()

    assert recovered is not None and recovered.id == "codex-1", (
        "a fresh reading after the probe interval must recover the entry"
    )
    assert len(readings) >= 2, "the entry was re-admitted without a fresh probe reading"


def test_delayed_probe_does_not_restart_relative_retry_deadline(tmp_path, monkeypatch):
    pool = _load(tmp_path, monkeypatch, [_entry(1, priority=5), _entry(2, priority=2)])
    _least_used(pool)
    start = time.time()
    now = start
    monkeypatch.setattr(time, "time", lambda: now)

    def probe(entry):
        nonlocal now
        assert entry.last_error_reset_at == start + 2
        now = start + 4
        return True

    monkeypatch.setattr(pool, "_codex_quota_restored_upstream", probe)
    rotated = pool.mark_exhausted_and_rotate(
        status_code=429,
        credential_id="codex-1",
        error_context={"reason": "usage_limit_reached", "message": "retry after 2 seconds"},
        failure_reason="rate_limit",
    )

    assert rotated is not None and rotated.id == "codex-2"
    failed = next(e for e in pool.entries() if e.id == "codex-1")
    assert failed.last_error_reset_at == start + 2
    assert failed.last_status_at == start
    assert failed.extra["failure_reason"] == "rate_limit"
    # The actual deadline passed during the probe; the probe hold must not extend it.
    recovered = pool.select()
    assert recovered is not None and recovered.id == "codex-1"


def test_rotation_returns_siblings_generation_adopted_during_rebench(tmp_path, monkeypatch):
    from hermes_cli.auth import write_credential_pool

    pool = _load(tmp_path, monkeypatch, [_entry(1, priority=5), _entry(2, priority=2)])
    _least_used(pool)
    monkeypatch.setattr(pool, "_codex_quota_restored_upstream", lambda entry: entry.id == "codex-1")
    record_pick = pool._record_pick
    fresh_pair = ("peer-new-access", "peer-new-refresh")

    def pick_then_peer_refresh(*args, **kwargs):
        picked = record_pick(*args, **kwargs)
        rows = [e.to_dict() for e in pool.entries()]
        sibling = next(row for row in rows if row["id"] == "codex-2")
        sibling["access_token"], sibling["refresh_token"] = fresh_pair
        write_credential_pool("openai-codex", rows)
        return picked

    monkeypatch.setattr(pool, "_record_pick", pick_then_peer_refresh)
    rotated = _bench(pool, "codex-1")

    assert rotated is not None and rotated.id == "codex-2"
    live = next(e for e in pool.entries() if e.id == rotated.id)
    assert (live.access_token, live.refresh_token) == fresh_pair
    assert (rotated.runtime_api_key, rotated.refresh_token) == fresh_pair
    assert rotated.request_count == live.request_count == 1
