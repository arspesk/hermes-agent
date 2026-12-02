"""Credential selection for ``CredentialPool``: ``select`` (rotates and counts), ``choose`` plus
``commit`` (the same choice, recorded only once the key is used) and ``peek`` (reads only)."""
from __future__ import annotations

import logging
import random
import time
from dataclasses import replace
from typing import Any, Callable, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from agent.credential_pool import PooledCredential

logger = logging.getLogger(__name__)

# Maps a row's stored base URL to the URL a client built from it calls (MiniMax rows store
# ``/anthropic``; a chat-completions client calls the ``/v1`` sibling).
AsCalled = Optional[Callable[[str], str]]


def _serving(entries: list, endpoint_url: Optional[str], as_called: AsCalled = None) -> list:
    """``entries`` that serve ``endpoint_url`` (all of them when it is None); see ``AsCalled``."""
    from agent.credential_pool import credential_pool_entry_serves_endpoint as serves
    if endpoint_url is None:
        return entries
    if as_called is None:
        return [e for e in entries if serves(e, endpoint_url)]
    from hermes_cli.route_identity import normalize_route_base_url as norm
    target = norm(as_called(endpoint_url))
    return [e for e in entries
            if not (url := getattr(e, "runtime_base_url", None) or getattr(e, "base_url", None)) or norm(as_called(url)) == target]


class CredentialPoolSelectionMixin:
    def _prefer_owned_entries(self, available: list[PooledCredential]) -> list[PooledCredential]:
        """Anthropic: use a borrowed Claude Code login only as a last resort.

        Any available Hermes-owned (or explicit env) credential wins, whatever
        the rotation strategy, so round-robin/random/least-used never put a
        Hermes session on Claude Code's token while Hermes has its own.
        """
        from agent.credential_pool import CLAUDE_CODE_POOL_SOURCE
        if self.provider != "anthropic":
            return available
        owned = [e for e in available if e.source != CLAUDE_CODE_POOL_SOURCE]
        return owned or available

    def select(self, *, model: Optional[str] = None, endpoint_url: Optional[str] = None) -> Optional[PooledCredential]:
        entry, pending_refresh = self._select_under_lock(model=model, endpoint_url=endpoint_url)
        if pending_refresh:
            self._refresh_pending_entries(pending_refresh)
            # Re-select now that the refreshed entries are back in the pool.
            if entry is None:
                entry, _ = self._select_under_lock(model=model, endpoint_url=endpoint_url)
        if entry is not None:
            self._unmatched_rotation_streak = 0
        return entry

    def _select_under_lock(
        self, *, model: Optional[str] = None, endpoint_url: Optional[str] = None,
    ) -> tuple[Optional[PooledCredential], list[PooledCredential]]:
        with self._lock:
            return self._select_unlocked(model=model, endpoint_url=endpoint_url)

    def _select_unlocked(
        self, *, refresh: bool = True, count: bool = True, model: Optional[str] = None,
        endpoint_url: Optional[str] = None, exclude_ids: Optional[set[str]] = None,
    ) -> tuple[Optional[PooledCredential], list[PooledCredential]]:
        """Select the best available entry; returns ``(entry, pending_refresh)``.

        ``count=False`` skips the ``request_count`` bump for selections that are
        not going to serve a request (a forced-refresh target lookup).
        ``exclude_ids`` refuses entries outright (no sync, no probe, no
        cooldown clearing), used to rotate past a credential that just failed.
        """
        available, pending_refresh = self._available_entries(
            clear_expired=True, refresh=refresh, model=model, exclude_ids=exclude_ids,
        )
        available = _serving(available, endpoint_url)
        # clawbro-local: borrowed Claude Code login only as a last resort.
        available = self._prefer_owned_entries(available)
        if not available:
            self._current_id = None
            self._log_no_available_entries()
            return None, pending_refresh

        # The pool recovered; re-arm the throttle so a later re-exhaustion
        # logs immediately.
        self._last_no_entries_log_at = None
        return self._record_pick(self._strategy_pick(available), available, count=count), pending_refresh

    def _rotate_past_failed_entry(
        self, failed: PooledCredential, re_admitted: PooledCredential, *,
        failed_runtime_key: Optional[str], status_code: Optional[int],
        error_context: Optional[dict[str, Any]], failure_reason: Optional[str], label: str,
    ) -> Optional[PooledCredential]:
        """Re-bench the entry selection just handed back and rotate PAST it.

        Reaching here means ``_select_unlocked`` returned the entry that was just benched: the
        auth-store sync adopted fresher tokens, or a Codex quota probe false-positive lifted the
        bench mid-selection. Returning it reports a rotation without changing the credential, so
        the caller retries the same 429 forever (#97315); returning ``None`` reads as "pool
        empty" and falls back to the profile's next provider even when a healthy sibling account
        is available. So: re-bench when the verdict still applies (an unchanged key, a probe
        false-positive, or a non-401 account failure), then select again with the failed entry
        excluded. A 401 never re-benches an adopted pair — it belongs to the failed token
        generation. ``None`` only when nothing else is available.
        """
        probe_restored = re_admitted.id in self._probe_restored_ids
        unchanged_key = getattr(re_admitted, "runtime_api_key", None) == failed_runtime_key
        probe_false_positive = unchanged_key or probe_restored
        if unchanged_key:
            logger.warning(
                "credential pool: rotation selected the same failed %s entry %s with an "
                "unchanged key — refusing retry loop", self.provider, label,
            )
        elif probe_restored:
            logger.warning(
                "credential pool: rotation re-admitted %s after the quota probe reported it "
                "restored — refusing retry loop", label,
            )
        else:
            logger.warning(
                "credential pool: rotation returned the just-marked entry %s — treating as "
                "no-recovery so the failure surfaces", label,
            )
        # A changed key means a NEWER token generation than the one that failed was adopted. Any
        # 401 (terminal or not) belongs to the failed generation and must not kill the adopted
        # pair (#120815); a non-401 account failure (a 429 usage limit, a 402) still benches the
        # account. A probe false-positive still re-benches: that reading re-admitted this very
        # entry on a stale verdict, so the bench it lifted is restored whatever the status code.
        generation_scoped = status_code == 401 or self._terminal_auth_verdict(
            re_admitted, status_code, error_context,
        )
        if probe_false_positive or not generation_scoped:
            self._mark_exhausted(
                re_admitted, status_code, error_context, failure_reason=failure_reason,
            )
            # The bench we just restored must outlive the selection pass: the cached usage-probe
            # verdict that re-admitted the entry (or the same account's cached window) may not
            # lift it again for one probe interval.
            if self.provider == "openai-codex":
                self._hold_quota_probe(re_admitted)
        self._current_id = None
        rotated, _pending = self._select_unlocked(refresh=False, exclude_ids={failed.id})
        if rotated is not None:
            logger.info(
                "credential pool: rotated to %s (excluded %s: %s)",
                rotated.label or rotated.id[:8],
                label,
                "probe false-positive" if probe_false_positive else "key changed after the failure",
            )
        return rotated

    def _select_after_failure(
        self, benched: PooledCredential,
    ) -> tuple[Optional[PooledCredential], list[PooledCredential]]:
        """Select for a rotation using the snapshot of the just-benched entry.

        ``_available_entries(clear_expired=True)`` asks the Codex quota probe about every
        exhausted row, and a cached "restored" reading clears the bench a live failure just
        wrote. When the strategy then picks a sibling (``round_robin``, ``least_used``, or the
        failed row not top priority under ``fill_first``) the no-recovery guard never sees it:
        the failed row ends the rotation ``ok`` and the next selection that prefers it spends
        another request on the same 429. Selection handing the failed row itself back stays
        ``_rotate_past_failed_entry``'s job; here the picked sibling is returned after the false
        positive is undone, with the probe held for one interval so the lift cannot recur.
        """
        entry, pending = self._select_unlocked(refresh=False)
        if entry is None or entry.id == benched.id or benched.id not in self._probe_restored_ids:
            return entry, pending
        from agent.credential_pool import _CLEAR_STATUS

        current = self._find(lambda e: e.id == benched.id) or benched
        # Restore only the failure state on the live row. Reinterpreting the raw error here
        # would restart relative cooldowns and redact against a potentially different pair.
        extra = dict(current.extra)
        extra.pop("failure_reason", None)
        if "failure_reason" in benched.extra:
            extra["failure_reason"] = benched.extra["failure_reason"]
        self._adopt(current, extra=extra, **{field: getattr(benched, field) for field in _CLEAR_STATUS})
        if self.provider == "openai-codex":
            self._hold_quota_probe(current)
        logger.warning(
            "credential pool: quota probe re-admitted failed %s entry %s during rotation — "
            "restored its bench and held the probe",
            self.provider, benched.label or benched.id[:8],
        )
        # The re-bench write can adopt a peer's newer pair for the already-picked sibling.
        return self._find(lambda e: e.id == entry.id) or entry, pending

    def _terminal_auth_verdict(
        self, entry: PooledCredential, status_code: Optional[int], error_context: Optional[dict[str, Any]],
    ) -> bool:
        """Whether this failure would mark *entry* DEAD (a terminal OAuth state)."""
        from agent.credential_pool import _normalize_error_context
        normalized = _normalize_error_context(
            error_context, (entry.access_token, entry.refresh_token, entry.agent_key),
        )
        return self._is_terminal_auth_failure(status_code, normalized)

    def _quota_probe_restored(self, entry: PooledCredential) -> bool:
        """``_codex_quota_restored_upstream``, minus entries a live 429 just re-benched.

        The probe caches its verdict per access token for ``CODEX_QUOTA_PROBE_MIN_INTERVAL_SECONDS``,
        so a cached "restored" reading taken before (or alongside) the inference 429 would lift
        the bench that failure just wrote. A live 429 outranks that cached reading for one probe
        interval; after it a fresh reading is a genuine recovery and is honoured. An elapsed
        ``last_error_reset_at`` wins first regardless — this only gates the probe.
        """
        if self._quota_probe_hold_until.get(entry.id, 0.0) > time.time():
            return False
        self._quota_probe_hold_until.pop(entry.id, None)
        self._probe_restored_ids.discard(entry.id)
        restored = self._codex_quota_restored_upstream(entry)
        if restored:
            self._probe_restored_ids.add(entry.id)
        return restored

    def _hold_quota_probe(self, entry: PooledCredential) -> None:
        """Keep a bench this rotation just restored from being lifted by a cached probe verdict.

        ``_probe_codex_quota_restored`` caches its answer per access token for one probe
        interval; a cached "restored" reading (taken before or alongside the inference 429) is
        what re-admitted the just-benched entry. Holding the probe off for that interval means
        the next plain selection skips the entry too, and a fresh reading after it — a genuine
        recovery — wins again. An elapsed ``last_error_reset_at`` always wins first, and only
        Codex rate-limit benches consult the probe at all.
        """
        from hermes_cli.auth_codex import CODEX_QUOTA_PROBE_MIN_INTERVAL_SECONDS
        self._quota_probe_hold_until[entry.id] = (
            time.time() + CODEX_QUOTA_PROBE_MIN_INTERVAL_SECONDS
        )

    def _strategy_pick(self, available: list[PooledCredential]) -> PooledCredential:
        from agent.credential_pool import STRATEGY_LEAST_USED, STRATEGY_RANDOM
        if self._strategy == STRATEGY_RANDOM:
            return random.choice(available)
        if self._strategy == STRATEGY_LEAST_USED and len(available) > 1:
            return min(available, key=lambda e: e.request_count)
        return available[0]

    def _record_pick(self, entry: PooledCredential, available: list[PooledCredential], *, count: bool = True) -> PooledCredential:
        from agent.credential_pool import STRATEGY_ROUND_ROBIN
        # Count the selection under every strategy. The counter is ``least_used``'s
        # baseline and reaches auth.json on the next persist (exhaustion, rotation,
        # refresh); it used to move only while ``least_used`` was active.
        if count:
            entry = self._adopt(entry, persist=False, request_count=entry.request_count + 1)
        if self._strategy == STRATEGY_ROUND_ROBIN and len(available) > 1:
            rotated = [candidate for candidate in self._entries if candidate.id != entry.id]
            rotated.append(replace(entry, priority=len(self._entries) - 1))
            self._entries = [replace(candidate, priority=idx) for idx, candidate in enumerate(rotated)]
            self._persist()
            entry = self._find(lambda candidate: candidate.id == entry.id) or entry
        self._current_id = entry.id
        return entry

    def choose(self, *, model: Optional[str] = None, endpoint_url: Optional[str] = None,
               as_called: AsCalled = None) -> Optional[PooledCredential]:
        """The entry ``select`` would pick now, without counting it, rotating the pool, refreshing a token
        or saving anything; ``commit`` records it once its key is actually used. Under ``random`` a later
        ``select`` may pick another entry."""
        with self._lock:
            available = self._prefer_owned_entries(
                _serving(self._available_entries(model=model)[0], endpoint_url, as_called))
            return self._strategy_pick(available) if available else None

    def commit(self, credential_id: str, *, model: Optional[str] = None, endpoint_url: Optional[str] = None,
               as_called: AsCalled = None) -> Optional[PooledCredential]:
        """Record a ``choose`` result as used: its request count and the round-robin order move the way
        ``select`` moves them. None when the entry is no longer available."""
        with self._lock:
            available = self._prefer_owned_entries(
                _serving(self._available_entries(clear_expired=True, model=model)[0], endpoint_url, as_called))
            entry = next((e for e in available if e.id == credential_id), None)
            if entry is None:
                return None
            self._last_no_entries_log_at = None
            return self._record_pick(entry, available)

    def peek(self, *, model: Optional[str] = None, endpoint_url: Optional[str] = None) -> Optional[PooledCredential]:
        from agent.credential_pool import credential_pool_entry_serves_endpoint
        with self._lock:  # the current entry, else the first available; with ``model``: the current one if available
            current = self._current_unlocked()
            if current is not None and model is None and (
                endpoint_url is None or credential_pool_entry_serves_endpoint(current, endpoint_url)
            ):
                return current
            available = self._prefer_owned_entries(_serving(self._available_entries(model=model)[0], endpoint_url))
            return next((e for e in available if current and e.id == current.id), next(iter(available), None))
