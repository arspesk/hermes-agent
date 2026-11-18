"""Media-only Discord messages must be titled from their content, never the synthetic placeholder."""

import pytest

from agent.title_generator import build_title_input, derive_title, is_titleable_user_message

P = "(The user sent a message with no text content)"
IMG = ("[The user sent an image~ Here's what I can see:\nA bar chart of Q3 revenue by region.]\n"
       "[If you need a closer look, use vision_analyze with image_url: /tmp/a.png ~]")


@pytest.mark.parametrize("msg,expected", [
    (f'"Plan my week around the gym"\n\n[Arsenii P] {P}', '"Plan my week around the gym"'),
    (f'"Plan my week around the gym"\n\n{P}', '"Plan my week around the gym"'),
    (f"{IMG}\n\n[Arsenii P] {P}", "A bar chart of Q3 revenue by region."),
])
def test_media_titles_come_from_content(msg, expected):
    assert is_titleable_user_message(msg)
    assert build_title_input(msg) == expected


@pytest.mark.parametrize("msg", [P, f"[Arsenii P] {P}"])
def test_placeholder_only_is_untitleable(msg):
    assert not is_titleable_user_message(msg)
    assert derive_title(msg) is None


@pytest.mark.parametrize("msg", [
    "Why does my connection pool exhaust after a deploy?",
    "[Arsenii P] fix my cron",
    "what does 'no text content' mean in an API error?",
])
def test_text_openers_unchanged(msg):
    assert build_title_input(msg) == msg


def test_media_prefix_drops_placeholder_behind_sender_prefix():
    from gateway.run_inbound import GatewayInboundMixin as G
    f = G._prepend_media_prefix
    assert f('"hello"', f"[Arsenii P] {P}") == '"hello"'
    assert f('"hello"', P) == '"hello"'
    assert f('"hello"', "[Arsenii P] real text") == '"hello"\n\n[Arsenii P] real text'
    assert f('"hello"', "real text") == '"hello"\n\nreal text'


def test_native_image_default_caption_not_titled_and_placeholder_not_sent():
    from agent.image_routing import build_native_content_parts
    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        f.write(b"\x89PNG\r\n\x1a\n")
    try:
        parts, _ = build_native_content_parts(f"[Arsenii P] {P}", [f.name])
    finally:
        os.unlink(f.name)
    text = parts[0]["text"]
    assert "no text content" not in text and text.startswith("What do you see in this image?")
    assert not is_titleable_user_message(text)
    assert is_titleable_user_message(text.replace("What do you see in this image?", "Is this chart right?"))


def test_media_opener_titled_from_reply(monkeypatch):
    import agent.title_generator as tg
    from types import SimpleNamespace
    started = []
    monkeypatch.setattr(tg, "_auto_title_enabled", lambda: True)
    monkeypatch.setattr(tg, "_model_title_upgrade_enabled", lambda: True)
    monkeypatch.setattr(tg, "start_title_upgrade", lambda t: started.append(t))
    monkeypatch.setattr("agent.memory_provider.spawn_context_thread", lambda fn, name, args, kwargs: SimpleNamespace(args=args))
    db = SimpleNamespace(get_session_title=lambda sid: "")
    agent = SimpleNamespace(_session_db=db, session_id="s1", platform="discord")
    # real opener shapes: untitleable by design (default caption / video note), so not a "real user turn"
    one = [{"role": "user", "content": "What do you see in this image?\n\n[Image attached at: /tmp/a.png]"}]
    assert not tg.is_titleable_user_message(one[0]["content"])
    reply = "Screenshot of a **SoFi** Payment Sent confirmation for $280."
    assert tg.title_media_opener_from_reply(agent, one, reply)
    assert started[0].args[2] == "Screenshot of a SoFi Payment Sent confirmation for $280."
    # already titled, 2nd turn, interrupted -> no-op
    assert not tg.title_media_opener_from_reply(SimpleNamespace(_session_db=SimpleNamespace(get_session_title=lambda s: "x"), session_id="s1", platform="discord"), one, reply)
    assert not tg.title_media_opener_from_reply(agent, one + [{"role": "assistant", "content": "a"}, {"role": "user", "content": "b"}], reply)
    assert not tg.title_media_opener_from_reply(agent, one, reply, interrupted=True)


def test_video_only_opener():
    from gateway.run_inbound import GatewayInboundMixin as G
    out = G._prepend_inbound_media_file_notes(f"[Arsenii P] {P}", [], ["/tmp/1_2_clip.mp4"])
    assert "no text content" not in out and "clip.mp4" in out
    assert not is_titleable_user_message(out)
    typed = G._prepend_inbound_media_file_notes("[Arsenii P] what happens at 0:42?", [], ["/tmp/1_2_clip.mp4"])
    assert "what happens at 0:42?" in typed and is_titleable_user_message(typed)
    assert build_title_input(typed) == "[Arsenii P] what happens at 0:42?"
    assert G._drop_empty_placeholder("[A] real") == "[A] real"


def test_video_opener_titled_from_reply(monkeypatch):
    import agent.title_generator as tg
    from types import SimpleNamespace
    from gateway.run_inbound import GatewayInboundMixin as G
    started = []
    monkeypatch.setattr(tg, "_auto_title_enabled", lambda: True)
    monkeypatch.setattr(tg, "_model_title_upgrade_enabled", lambda: True)
    monkeypatch.setattr(tg, "start_title_upgrade", lambda t: started.append(t))
    monkeypatch.setattr("agent.memory_provider.spawn_context_thread", lambda fn, name, args, kwargs: SimpleNamespace(args=args))
    agent = SimpleNamespace(_session_db=SimpleNamespace(get_session_title=lambda s: ""), session_id="s", platform="discord")
    opener = G._prepend_inbound_media_file_notes(f"[Arsenii P] {P}", [], ["/tmp/1_2_clip.mov"])
    msgs = [{"role": "user", "content": opener}, {"role": "assistant", "content": ""}, {"role": "tool", "content": "{}"}]
    assert tg.title_media_opener_from_reply(agent, msgs, "A 1-second clip from a car at a gas station.")
