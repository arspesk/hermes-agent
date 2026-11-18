"""clawbro-local F1: a ``backups`` symlink never sits on the config-load path.

~/.hermes/backups links to an external drive whose reads can block forever (2026-09-29
hindsight-api outage). v0.22 writes a ``good`` config copy on every load, under the gateway's
config lock, so with a linked ``backups`` the copies live in ``state/config-backups`` instead.
The link targets here are mode 000: any read or write through the link fails the test.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli.config_backups import backup_config, backups_dir, list_config_backups, load_newest_good_backup

REPO = Path(__file__).resolve().parents[2]
GOOD = "model:\n  default: test/linked\napprovals:\n  deny:\n    - 'curl*evil*'\n"
BROKEN = "approvals:\n  deny: [unclosed\n"


@pytest.fixture
def linked_home(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    target = tmp_path / "external"
    target.mkdir()
    (home / "backups").symlink_to(target)
    target.chmod(0)
    try:
        yield home, target
    finally:
        target.chmod(0o755)
        assert list(target.iterdir()) == [], "something wrote through the backups link"


def _fresh_load(home: Path) -> dict:
    env = {**os.environ, "HERMES_HOME": str(home), "PYTHONPATH": str(REPO)}
    proc = subprocess.run(
        [sys.executable, "-c", "import json; from hermes_cli.config import load_config; print(json.dumps(load_config()))"],
        cwd=REPO, env=env, text=True, capture_output=True, check=True, stdin=subprocess.DEVNULL,
    )
    return json.loads(proc.stdout)


def test_linked_backups_dir_keeps_copies_internal(linked_home):
    home, _target = linked_home
    cfg = home / "config.yaml"
    cfg.write_text(GOOD, encoding="utf-8")

    dest = backup_config(cfg, "good")

    assert backups_dir(cfg) == home / "state" / "config-backups"
    assert dest is not None and dest.parent == home / "state" / "config-backups"
    assert list_config_backups(cfg, "good") == [dest]
    assert load_newest_good_backup(cfg)["model"]["default"] == "test/linked"


def test_real_backups_dir_keeps_upstream_location(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(GOOD, encoding="utf-8")
    (tmp_path / "backups").mkdir()

    dest = backup_config(cfg, "good")

    assert dest is not None and dest.parent == tmp_path / "backups" / "config"
    assert not (tmp_path / "state").exists()


def test_fresh_process_load_and_recovery_never_touch_the_link(linked_home):
    home, _target = linked_home
    cfg = home / "config.yaml"
    cfg.write_text(GOOD, encoding="utf-8")
    assert _fresh_load(home)["model"]["default"] == "test/linked"
    assert list((home / "state" / "config-backups").glob("config.yaml.good.*"))

    cfg.write_text(BROKEN, encoding="utf-8")
    recovered = _fresh_load(home)

    assert recovered["approvals"]["deny"] == ["curl*evil*"]
    assert cfg.read_text(encoding="utf-8") == BROKEN


def test_fix_hint_names_the_dir_in_use(tmp_path, monkeypatch):
    from hermes_cli.config_read_errors import _backups_dir_display

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert _backups_dir_display().endswith("/backups/config/")
    (tmp_path / "backups").symlink_to(tmp_path / "missing-drive")
    assert _backups_dir_display().endswith("/state/config-backups/")


def test_internal_copies_are_private_to_profile_export():
    from hermes_cli.profiles import profile_path_is_private

    assert profile_path_is_private(("state", "config-backups", "config.yaml.good.20261014-000000"))
    assert not profile_path_is_private(("state", "gateway.heartbeat"))
