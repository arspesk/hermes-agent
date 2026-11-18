"""ModelPickerView ``picker_labels`` / ``selection_warnings`` (reuse by plugins).

``/model`` must stay byte-identical (defaults), while a caller such as the
/media plugin can relabel every user-visible string and skip the chat-model
cost confirmation.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from plugins.platforms.discord.adapter import (
    _MODEL_PICKER_DEFAULT_LABELS,
    ModelPickerView,
)

PROVIDERS = [{"slug": "xai", "name": "xAI", "models": ["grok-imagine-image"],
              "total_models": 1, "is_current": True}]


def _view(**kw):
    async def on_selected(chat_id, model_id, provider_slug):
        return f"set {provider_slug}/{model_id}"

    return ModelPickerView(
        providers=PROVIDERS, current_model="grok-imagine-image", current_provider="xai",
        session_key="s", on_model_selected=on_selected, allowed_user_ids={"1"}, **kw,
    )


def _interaction(events):
    async def edit_message(**kwargs):
        events.append(("edit", kwargs["embed"].title, kwargs["embed"].description))

    async def edit_original(**kwargs):
        events.append(("final", kwargs["embed"].title, kwargs["embed"].description))

    return SimpleNamespace(
        user=SimpleNamespace(id=1), channel_id=9, data={"values": ["grok-imagine-image"]},
        response=SimpleNamespace(defer=AsyncMock(), send_message=AsyncMock(),
                                 edit_message=AsyncMock(side_effect=edit_message)),
        edit_original_response=AsyncMock(side_effect=edit_original),
    )


def test_default_labels_are_the_model_strings():
    view = _view()
    assert view.labels == _MODEL_PICKER_DEFAULT_LABELS
    assert view.selection_warnings is True
    desc = view._provider_step_description()
    assert desc.startswith("Current model: `grok-imagine-image`\nProvider: ")
    assert desc.endswith("\n\nSelect a provider:")


@pytest.mark.asyncio
async def test_custom_labels_and_no_selection_warning(monkeypatch):
    import hermes_cli.model_selection_guards as guards

    monkeypatch.setattr(guards, "combined_selection_warning",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("warning probed")))
    events = []
    view = _view(picker_labels={"title": "🖼️ Image", "intro": "now: xai",
                                "switching_title": "Saving", "switching": "to {model}",
                                "switched_title": "Saved"},
                 selection_warnings=False)
    assert view._provider_step_description() == "now: xai\n\nSelect a provider:"
    view._selected_provider = "xai"
    await view._on_model_selected(_interaction(events))
    assert events == [("edit", "Saving", "to grok-imagine-image"),
                      ("final", "Saved", "set xai/grok-imagine-image")]


@pytest.mark.asyncio
async def test_cancel_uses_labels():
    events = []
    view = _view(picker_labels={"title": "T", "cancelled": "nothing changed"})
    await view._on_cancel(_interaction(events))
    assert events == [("edit", "T", "nothing changed")]
    events.clear()
    await _view()._on_cancel(_interaction(events))
    assert events == [("edit", "⚙ Model Configuration", "Model selection cancelled.")]
