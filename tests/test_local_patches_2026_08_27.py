"""send_message_tool must apply the config->env media policy bridge.

Regression: `hermes send "MEDIA:<path under gateway.media_delivery_allow_dirs>"`
dropped the attachment because the standalone CLI never bridged
gateway.media_delivery_allow_dirs into HERMES_MEDIA_ALLOW_DIRS (only
gateway/run.py and cron/scheduler.py did). Verified live 2026-08-27.
"""
import os


def test_send_message_tool_bridges_media_policy(tmp_path, monkeypatch):
    allow_dir = tmp_path / "harness"
    allow_dir.mkdir()
    shot = allow_dir / "shot.png"
    shot.write_bytes(b"\x89PNG\r\n\x1a\n")

    monkeypatch.delenv("HERMES_MEDIA_ALLOW_DIRS", raising=False)

    import hermes_cli.config as hc

    monkeypatch.setattr(
        hc, "load_config",
        lambda *a, **k: {"gateway": {"media_delivery_allow_dirs": [str(allow_dir)]}},
    )

    import tools.send_message_tool as smt

    # The bridge must have run by the time filtering happens.
    smt._apply_media_policy_env_once()

    from gateway.platforms.base import validate_media_delivery_path

    assert validate_media_delivery_path(str(shot)) == str(shot)
    assert os.environ.get("HERMES_MEDIA_ALLOW_DIRS") == str(allow_dir)
