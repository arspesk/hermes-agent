"""self-watch's SKILL.md size watch must measure what skill_manage enforces.

The block is ``len(content) > MAX_SKILL_CONTENT_CHARS`` on a decoded ``str``
(``tools/skill_manager_tool.py``) — CHARACTERS. The checker measured
``stat().st_size`` — BYTES. SKILL.md files here are full of em dashes, arrows
and emoji, so the two diverge by hundreds of characters: measured 2026-09-21,
``devops/llm-gateway-routing/SKILL.md`` was 99,692 chars / 100,244 bytes and was
reported as "OVER the cap, unwritable until trimmed" while it was writable.

For UTF-8 bytes >= chars always, so the bug was false-alarm-only. It could not
miss a real overage — but it does tell an operator to gut a file that needs no
gutting, and the recovery it recommends (move content into ``references/``) is
not free to do or to undo.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from tools.skill_manager_tool import MAX_SKILL_CONTENT_CHARS

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "skills/personal/self-watch/scripts/check_skill_sizes.py"
)


@pytest.fixture
def checker(tmp_path, monkeypatch):
    """Load the user-config script with SKILLS_ROOT pointed at a temp tree."""
    if not SCRIPT.exists():
        pytest.skip(f"user-config script not present: {SCRIPT}")
    spec = importlib.util.spec_from_file_location("_check_skill_sizes", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "SKILLS_ROOT", tmp_path)
    return module


def _write_skill(root: Path, name: str, chars: int, *, filler: str) -> Path:
    """A SKILL.md of exactly *chars* characters, built from *filler*."""
    path = root / name / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text((filler * (chars // len(filler) + 1))[:chars], encoding="utf-8")
    assert len(path.read_text(encoding="utf-8")) == chars
    return path


def test_the_checker_counts_the_same_unit_skill_manage_blocks_on(
    checker, tmp_path, capsys
):
    """Under the CHAR cap but over the BYTE count must not report as over."""
    # "— " is 4 bytes / 2 chars, so this lands ~1.6K bytes over the cap while
    # staying 308 chars under it: the live shape that false-alarmed.
    path = _write_skill(
        tmp_path, "emdash-heavy", MAX_SKILL_CONTENT_CHARS - 308, filler="— "
    )
    assert path.stat().st_size > MAX_SKILL_CONTENT_CHARS, (
        "fixture is not multi-byte enough to distinguish bytes from chars"
    )

    rc = checker.main()
    out = capsys.readouterr().out

    assert "OVER the" not in out, (
        "a writable file was reported as over the cap — the checker is measuring "
        f"bytes, not characters. output: {out!r}"
    )
    # Correctly surfaced as a P2 watch instead.
    assert "P2:" in out and "emdash-heavy" in out
    assert rc == 1


def test_a_genuinely_over_cap_skill_is_still_reported(checker, tmp_path, capsys):
    """The fix must not trade a false positive for a false negative."""
    _write_skill(
        tmp_path, "actually-too-big", MAX_SKILL_CONTENT_CHARS + 1, filler="x"
    )
    rc = checker.main()
    out = capsys.readouterr().out
    assert "P1:" in out and "OVER the" in out and "actually-too-big" in out
    assert rc == 1


def test_a_comfortable_skill_reports_healthy(checker, tmp_path, capsys):
    _write_skill(tmp_path, "small", 1_000, filler="x")
    rc = checker.main()
    assert rc == 0
    assert "OK —" in capsys.readouterr().out
