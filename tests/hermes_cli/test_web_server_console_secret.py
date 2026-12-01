"""The Mac console's VNC password is write-only through the settings API: the gateway presents it to Screen
Sharing, so no client (Desktop settings page, dashboard, an exported config) can read it back."""

import pytest

_SECRET = "console-vnc-secret-9f3a"


@pytest.fixture
def client(monkeypatch, _isolate_hermes_home):
    try:
        from starlette.testclient import TestClient
    except ImportError:
        pytest.skip("fastapi/starlette not installed")
    import hermes_state
    from hermes_constants import get_hermes_home
    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN

    monkeypatch.setattr(hermes_state, "DEFAULT_DB_PATH", get_hermes_home() / "state.db")
    c = TestClient(app)
    c.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return c


def _alias(name):
    from hermes_cli.config import save_config, load_config
    cfg = load_config()
    cfg.setdefault("computer_use", {})["host_display"] = {"vnc_password_env": name}
    save_config(cfg)


@pytest.mark.parametrize("alias", [None, "MY_MINI_VNC"])
def test_reveal_refuses_the_default_and_the_configured_alias(client, alias):
    from hermes_cli.config import save_env_value
    from tools.bot_desktop import host_display
    if alias:
        _alias(alias)
    name = alias or host_display.DEFAULT_PASSWORD_ENV
    save_env_value(name, _SECRET)
    resp = client.post("/api/env/reveal", json={"key": name})
    assert resp.status_code == 403
    assert _SECRET not in resp.text


def test_the_default_name_stays_unrevealable_after_the_alias_moves(client):
    from hermes_cli.config import save_env_value
    from tools.bot_desktop import host_display
    _alias("MY_MINI_VNC")
    save_env_value(host_display.DEFAULT_PASSWORD_ENV, _SECRET)  # an old value left under the default name
    assert client.post("/api/env/reveal", json={"key": host_display.DEFAULT_PASSWORD_ENV}).status_code == 403


def test_reveal_still_works_for_every_other_secret(client):
    from hermes_cli.config import save_env_value
    save_env_value("TEST_REVEAL_KEY", "ordinary-value")
    resp = client.post("/api/env/reveal", json={"key": "TEST_REVEAL_KEY"})
    assert resp.status_code == 200 and resp.json()["value"] == "ordinary-value"


@pytest.mark.parametrize("alias", [None, "MY_MINI_VNC"])
def test_env_listing_shows_presence_only_for_the_console_secret(client, alias):
    from hermes_cli.config import save_env_value
    from tools.bot_desktop import host_display
    if alias:
        _alias(alias)
    name = alias or host_display.DEFAULT_PASSWORD_ENV
    save_env_value(name, _SECRET)
    row = client.get("/api/env").json()[name]
    assert row["is_set"] is True
    assert _SECRET not in str(row) and _SECRET[:4] not in str(row) and _SECRET[-4:] not in str(row)


def test_the_settings_config_read_omits_the_inline_remote_password_and_a_save_keeps_it(client):
    from hermes_cli.config import load_config, save_config
    cfg = load_config()
    cfg["bot_desktop"] = {**cfg.get("bot_desktop", {}), "remote_endpoint": "100.64.0.1:5900",
                          "remote_password": "inline-remote-secret"}
    save_config(cfg)
    got = client.get("/api/config")
    assert got.status_code == 200
    assert "inline-remote-secret" not in got.text
    assert got.json()["bot_desktop"]["remote_endpoint"] == "100.64.0.1:5900"
    # The form PUTs back what it read; the password it never saw must survive that save on disk.
    assert client.put("/api/config", json={"config": got.json()}).status_code == 200
    assert load_config()["bot_desktop"]["remote_password"] == "inline-remote-secret"
