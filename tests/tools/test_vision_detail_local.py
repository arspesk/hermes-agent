"""Local patch (pc_vision detail): ``vision_analyze`` ``detail`` = overview|full.

* the handler forwards ``detail`` only when the call sets it (upstream call shape otherwise);
* the aux path marks overview calls with ``extra_body={"pc_vision_overview": True}``, which
  ``agent.pc_local_policy.apply_call_policy`` consumes (PC router) or strips (cloud);
* a region, or ``detail="full"``, never sends the overview marker; bad values are refused.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from tools import vision_tools


def _run(coro):
    return asyncio.run(coro)


@pytest.fixture
def native_calls(monkeypatch):
    seen = []

    async def _fake_native(image_url, question, task_id=None, region=None, **kw):
        seen.append(kw)
        return {"_multimodal": True, "content": []}

    monkeypatch.setattr(vision_tools, "_vision_analyze_native", _fake_native)
    monkeypatch.setattr(vision_tools, "_should_use_native_vision_fast_path", lambda: True)
    return seen


def test_handler_omits_detail_when_unset(native_calls):
    _run(vision_tools._handle_vision_analyze({"image_url": "x.png", "question": "q"}))
    assert native_calls == [{}]


@pytest.mark.parametrize("detail", ["overview", "full"])
def test_handler_forwards_explicit_detail(native_calls, detail):
    _run(vision_tools._handle_vision_analyze(
        {"image_url": "x.png", "question": "q", "detail": detail}))
    assert native_calls == [{"detail": detail}]


@pytest.fixture
def aux_calls(monkeypatch, tmp_path):
    calls = []

    async def _prepare(image_url, task_id, region, validate_decode=False):
        return SimpleNamespace(path=str(tmp_path / "img.png"), mime="image/png",
                               size_bytes=10, crop_offset=None)

    async def _encode(fn, *a, **k):
        return "data:image/png;base64,AAAA"

    async def _llm(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace()

    async def _vision_llm(call_kwargs, empty_log, response=None):
        return "described"

    async def _analysis(kind, image_url, user_prompt, model, stage):
        return await stage(user_prompt, {}, [])

    monkeypatch.setattr(vision_tools, "_prepare_image", _prepare)
    monkeypatch.setattr(vision_tools, "_run_encode_on_cpu_executor", _encode)
    monkeypatch.setattr(vision_tools, "async_call_llm", _llm)
    monkeypatch.setattr(vision_tools, "_call_vision_llm", _vision_llm)
    monkeypatch.setattr(vision_tools, "_load_auxiliary_client", lambda: None)
    monkeypatch.setattr(vision_tools, "_run_analysis", _analysis)
    return calls


def test_aux_default_is_overview_marker(aux_calls):
    _run(vision_tools.vision_analyze_tool("x.png", "p"))
    assert aux_calls[0]["extra_body"] == {"pc_vision_overview": True}


@pytest.mark.parametrize("kw", [{"detail": "full"}, {"region": [0, 0, 10, 10]}])
def test_aux_full_or_region_sends_no_marker(aux_calls, kw):
    _run(vision_tools.vision_analyze_tool("x.png", "p", **kw))
    assert "extra_body" not in aux_calls[0]


def test_aux_rejects_unknown_detail(aux_calls):
    with pytest.raises(ValueError, match="detail must be overview or full"):
        _run(vision_tools.vision_analyze_tool("x.png", "p", detail="huge"))
    assert aux_calls == []
