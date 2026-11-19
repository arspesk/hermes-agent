"""Fix-round regression tests for the staged Qwen four-source + mask expansion.

Covers the independent review's blockers B1-B4 and the secondary contract
issues. Every test that targets a FIXED behaviour fails against the immutable
``v1`` snapshot and passes against the corrected ``target`` (RED/GREEN via the
``PC_LOCAL_PLUGIN_PATH`` / ``PC_AI_ROUTER_PATH`` / ``PC_IMAGE_TOOL_PATH``
overrides).

The staged CORE tool is selected deterministically by pre-seeding
``sys.modules['tools.image_generation_tool']`` from the path given in
``PC_IMAGE_TOOL_PATH`` BEFORE importing/using a repo module that references it
(the repo registry uses ``importlib.import_module``, which honours
``sys.modules``).
"""

from __future__ import annotations

import base64
import hashlib
import importlib.machinery
import importlib.util
import io
import json
import os
import re
import sys
import types
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

# v0.22 merge: these tests deliberately load the DEPLOYED user plugin / PC router from
# ~/.hermes (read-only; override with PC_LOCAL_PLUGIN_PATH / PC_AI_ROUTER_PATH), which the
# upstream home-I/O guard (tests/home_io_guard.py) refuses. Writes still go to the isolated
# HERMES_HOME / tmp_path fixtures.
pytestmark = [pytest.mark.allow_real_home_io]

_HOME = Path.home()
PLUGIN_PATH = Path(
    os.environ.get("PC_LOCAL_PLUGIN_PATH")
    or (_HOME / ".hermes" / "plugins" / "image_gen" / "pc-local" / "__init__.py")
)
ROUTER_PATH = Path(
    os.environ.get("PC_AI_ROUTER_PATH")
    or (_HOME / ".hermes" / "scripts" / "pc_ai_router.py")
)

# ci-env: these load the DEPLOYED user plugin / router from ~/.hermes, which a CI checkout does not have.
# Skip cleanly when they are absent; on the live tree they run in full.
pytestmark.append(pytest.mark.skipif(
    not PLUGIN_PATH.exists() or not ROUTER_PATH.exists(),
    reason=f"deployed pc-local assets not present ({PLUGIN_PATH}, {ROUTER_PATH}); set PC_LOCAL_PLUGIN_PATH / PC_AI_ROUTER_PATH",
))
# Default to the checkout this test file lives in (in a live install that is
# ~/.hermes/hermes-agent, as before); never a different tree than the one under test.
REPO_ROOT = Path(os.environ.get("PC_REPO_ROOT") or Path(__file__).resolve().parents[2])
IMAGE_TOOL_PATH = Path(
    os.environ.get("PC_IMAGE_TOOL_PATH")
    or (REPO_ROOT / "tools" / "image_generation_tool.py")
)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent.image_gen_provider import ImageGenProvider

_CACHE: dict[str, Any] = {}


def _uniq(prefix: str, path: Path) -> str:
    return f"{prefix}_{hashlib.sha1(str(path).encode()).hexdigest()[:10]}"


def _load(path: Path, prefix: str, *, null_rotating: bool = False):
    key = f"{prefix}:{path}"
    if key not in _CACHE:
        name = _uniq(prefix, path)
        loader = importlib.machinery.SourceFileLoader(name, str(path))
        spec = importlib.util.spec_from_loader(name, loader)
        module = importlib.util.module_from_spec(spec)
        if null_rotating:
            import logging
            import logging.handlers

            class _Null(logging.Handler):
                def __init__(self, *a, **k):
                    super().__init__()

                def emit(self, record):
                    pass

            orig = logging.handlers.RotatingFileHandler
            logging.handlers.RotatingFileHandler = _Null
            try:
                loader.exec_module(module)
            finally:
                logging.handlers.RotatingFileHandler = orig
        else:
            loader.exec_module(module)
        _CACHE[key] = module
    return _CACHE[key]


def _load_core_tool(path: Path):
    """Load the staged core tool and make repo code use it via sys.modules."""
    key = f"core:{path}"
    if key not in _CACHE:
        name = "tools.image_generation_tool"
        loader = importlib.machinery.SourceFileLoader(name, str(path))
        spec = importlib.util.spec_from_loader(name, loader)
        module = importlib.util.module_from_spec(spec)
        loader.exec_module(module)
        sys.modules[name] = module
        _CACHE[key] = module
    return _CACHE[key]


@pytest.fixture(autouse=True)
def _reset_image_registry():
    from agent import image_gen_registry

    image_gen_registry._reset_for_tests()
    yield
    image_gen_registry._reset_for_tests()


@pytest.fixture
def plugin():
    return _load(PLUGIN_PATH, "pc_fix_plugin")


@pytest.fixture
def router():
    return _load(ROUTER_PATH, "pc_fix_router", null_rotating=True)


@pytest.fixture
def image_tool():
    return _load_core_tool(IMAGE_TOOL_PATH)


@pytest.fixture
def provider(plugin):
    return plugin.PCLocalImageGenProvider()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _png_bytes(color, size=(64, 64), mode="RGB") -> bytes:
    from PIL import Image

    if mode == "RGBA":
        im = Image.new("RGBA", size, color)
    else:
        im = Image.new("RGB", size, color)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def _write_png(path: Path, color, size=(64, 64), mode="RGB") -> Path:
    path.write_bytes(_png_bytes(color, size, mode))
    return path


def _mask_png_bytes(size=(64, 64), box=(16, 16, 48, 48)) -> bytes:
    from PIL import Image

    im = Image.new("L", size, 0)
    for x in range(box[0], box[2]):
        for y in range(box[1], box[3]):
            im.putpixel((x, y), 255)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


class _FakeResponse:
    def __init__(self, payload: dict[str, Any]):
        self._body = json.dumps(payload).encode()

    def read(self, *_a, **_k) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


class _Capture:
    def __init__(self, payload: Optional[dict[str, Any]] = None):
        self.calls: list[dict[str, Any]] = []
        self.payload = payload if payload is not None else {
            "data": [{"b64_json": base64.b64encode(_png_bytes((0, 255, 0))).decode()}]
        }

    def __call__(self, request, timeout=None, **_kwargs):
        self.calls.append(
            {
                "url": getattr(request, "full_url", str(request)),
                "data": getattr(request, "data", b""),
            }
        )
        return _FakeResponse(self.payload)


@pytest.fixture
def intercept(monkeypatch):
    cap = _Capture()
    monkeypatch.setattr(urllib.request, "urlopen", cap)
    return cap


def _body_json(cap: _Capture, index: int = 0) -> dict[str, Any]:
    return json.loads(cap.calls[index]["data"].decode())


# ---------------------------------------------------------------------------
# B1 — fail-closed mask validation at the real handler boundary
# ---------------------------------------------------------------------------


class _Recorder(ImageGenProvider):
    """A mask-capable / mask-incapable provider that records what it received."""

    def __init__(self, mask_modes, *, raise_caps=False):
        self._mask_modes = mask_modes
        self._raise_caps = raise_caps
        self.seen: Optional[dict[str, Any]] = None

    @property
    def name(self):
        return "pc-local"

    def capabilities(self):
        if self._raise_caps:
            raise RuntimeError("capabilities exploded")
        caps = {"modalities": ["text", "image"], "max_reference_images": 3}
        if self._mask_modes is not None:
            caps["mask_modes"] = self._mask_modes
        return caps

    def generate(self, prompt, aspect_ratio="landscape", **kwargs):
        self.seen = kwargs
        return {"success": True, "image": "x", "modality": "image",
                "provider": "pc-local", "model": kwargs.get("model", ""),
                "prompt": prompt, "aspect_ratio": aspect_ratio}


class TestB1HandlerMask:
    def _prep(self, image_tool, monkeypatch, recorder):
        from agent import image_gen_registry as reg
        from hermes_cli import plugins as plugins_module

        reg.register_provider(recorder)
        monkeypatch.setattr(plugins_module, "_ensure_plugins_discovered", lambda *a, **k: None)
        monkeypatch.setattr(image_tool, "_read_configured_image_provider", lambda: "pc-local")
        monkeypatch.setattr(image_tool, "_read_configured_image_model", lambda: None)

    def test_nonstring_mask_rejected(self, image_tool, monkeypatch):
        rec = _Recorder(["post_composite"])
        self._prep(image_tool, monkeypatch, rec)
        out = json.loads(image_tool._dispatch_to_plugin_provider(
            "edit", "square", image_url="base.png", mask_image_url=123))
        assert out["success"] is False
        assert out["error_type"] == "invalid_argument"
        assert rec.seen is None, "no unmasked provider call may run"

    def test_blank_mask_rejected(self, image_tool, monkeypatch):
        rec = _Recorder(["post_composite"])
        self._prep(image_tool, monkeypatch, rec)
        out = json.loads(image_tool._dispatch_to_plugin_provider(
            "edit", "square", image_url="base.png", mask_image_url="   "))
        assert out["success"] is False
        assert out["error_type"] == "invalid_argument"
        assert rec.seen is None

    def test_incapable_provider_rejected(self, image_tool, monkeypatch):
        rec = _Recorder([])
        self._prep(image_tool, monkeypatch, rec)
        out = json.loads(image_tool._dispatch_to_plugin_provider(
            "edit", "square", image_url="base.png", mask_image_url="mask.png"))
        assert out["success"] is False
        assert out["error_type"] == "mask_unsupported"
        assert rec.seen is None

    def test_capability_failure_fails_closed(self, image_tool, monkeypatch):
        rec = _Recorder(["post_composite"], raise_caps=True)
        self._prep(image_tool, monkeypatch, rec)
        out = json.loads(image_tool._dispatch_to_plugin_provider(
            "edit", "square", image_url="base.png", mask_image_url="mask.png"))
        assert out["success"] is False
        assert out["error_type"] == "capability_error"
        assert rec.seen is None

    def test_known_capable_provider_receives_mask(self, image_tool, monkeypatch):
        rec = _Recorder(["post_composite"])
        self._prep(image_tool, monkeypatch, rec)
        out = json.loads(image_tool._dispatch_to_plugin_provider(
            "edit", "square", image_url="base.png", mask_image_url="mask.png"))
        assert out["success"] is True, out
        assert rec.seen.get("mask_image_url") == "mask.png"

    def test_unknown_mode_not_supported(self, image_tool, monkeypatch):
        rec = _Recorder(["unknown-mode"])
        self._prep(image_tool, monkeypatch, rec)
        out = json.loads(image_tool._dispatch_to_plugin_provider(
            "edit", "square", image_url="base.png", mask_image_url="mask.png"))
        assert out["success"] is False
        assert out["error_type"] == "mask_unsupported"
        assert rec.seen is None

    def test_handler_fallback_rejects_mask(self, image_tool, monkeypatch):
        """No plugin provider + FAL fallback -> a supplied mask must be rejected,
        never silently run as an unmasked FAL edit."""
        monkeypatch.setattr(image_tool, "_dispatch_to_plugin_provider", lambda *a, **k: None)
        called = {"krea": 0, "fal": 0}
        monkeypatch.setattr(image_tool, "_maybe_route_managed_model",
                            lambda *a, **k: called.__setitem__("krea", called["krea"] + 1))
        monkeypatch.setattr(image_tool, "image_generate_tool",
                            lambda *a, **k: called.__setitem__("fal", called["fal"] + 1) or "{}")
        out = json.loads(image_tool._handle_image_generate(
            {"prompt": "edit", "image_url": "base.png", "mask_image_url": "mask.png"}))
        assert out["success"] is False
        assert out["error_type"] == "mask_unsupported"
        assert called == {"krea": 0, "fal": 0}, "no unmasked fallback may run"

    def test_handler_no_mask_fal_unaffected(self, image_tool, monkeypatch):
        monkeypatch.setattr(image_tool, "_dispatch_to_plugin_provider", lambda *a, **k: None)
        monkeypatch.setattr(image_tool, "_maybe_route_managed_model", lambda *a, **k: None)
        monkeypatch.setattr(image_tool, "image_generate_tool",
                            lambda *a, **k: json.dumps({"success": True, "image": "fal.png"}))
        out = json.loads(image_tool._handle_image_generate(
            {"prompt": "cat", "image_url": "base.png"}))
        assert out["success"] is True
        assert out["image"] == "fal.png"


class TestB1SourceValidation:
    def _prep(self, image_tool, monkeypatch, recorder):
        from agent import image_gen_registry as reg
        from hermes_cli import plugins as plugins_module

        reg.register_provider(recorder)
        monkeypatch.setattr(plugins_module, "_ensure_plugins_discovered", lambda *a, **k: None)
        monkeypatch.setattr(image_tool, "_read_configured_image_provider", lambda: "pc-local")
        monkeypatch.setattr(image_tool, "_read_configured_image_model", lambda: None)

    def test_blank_base_rejected_at_handler(self, image_tool, monkeypatch):
        rec = _Recorder(["post_composite"])
        self._prep(image_tool, monkeypatch, rec)
        out = json.loads(image_tool._dispatch_to_plugin_provider(
            "edit", "square", image_url="   "))
        assert out["success"] is False
        assert out["error_type"] == "invalid_argument"
        assert rec.seen is None

    def test_malformed_ref_entry_rejected_at_handler(self, image_tool, monkeypatch):
        rec = _Recorder(["post_composite"])
        self._prep(image_tool, monkeypatch, rec)
        out = json.loads(image_tool._dispatch_to_plugin_provider(
            "edit", "square", image_url="base.png", reference_image_urls=["ok.png", 5]))
        assert out["success"] is False
        assert out["error_type"] == "invalid_argument"
        assert rec.seen is None

    def test_non_list_refs_rejected_at_handler(self, image_tool, monkeypatch):
        rec = _Recorder(["post_composite"])
        self._prep(image_tool, monkeypatch, rec)
        out = json.loads(image_tool._dispatch_to_plugin_provider(
            "edit", "square", image_url="base.png", reference_image_urls={"a": 1}))
        assert out["success"] is False
        assert out["error_type"] == "invalid_argument"
        assert rec.seen is None

    def test_handler_blank_base_no_network(self, image_tool, monkeypatch, intercept):
        monkeypatch.setattr(image_tool, "_dispatch_to_plugin_provider", lambda *a, **k: None)
        out = json.loads(image_tool._handle_image_generate(
            {"prompt": "edit", "image_url": "   "}))
        assert out["success"] is False
        assert out["error_type"] == "invalid_argument"
        assert intercept.calls == []


# ---------------------------------------------------------------------------
# B2 — real image decode validation for every output
# ---------------------------------------------------------------------------


class TestB2OutputDecode:
    def test_text_generation_junk_rejected(self, provider, monkeypatch):
        monkeypatch.setattr(urllib.request, "urlopen",
                            _Capture({"data": [{"b64_json": base64.b64encode(b"NOT AN IMAGE").decode()}]}))
        out = provider.generate("a cat")
        assert out["success"] is False

    def test_unmasked_edit_junk_rejected(self, provider, monkeypatch, tmp_path):
        base = _write_png(tmp_path / "base.png", (255, 0, 0))
        monkeypatch.setattr(urllib.request, "urlopen",
                            _Capture({"data": [{"b64_json": base64.b64encode(b"NOT AN IMAGE").decode()}]}))
        out = provider.generate("edit", image_url=str(base))
        assert out["success"] is False

    def test_truncated_png_rejected(self, provider, monkeypatch, tmp_path):
        base = _write_png(tmp_path / "base.png", (255, 0, 0))
        good = _png_bytes((0, 255, 0))
        truncated = good[: len(good) // 2]
        monkeypatch.setattr(urllib.request, "urlopen",
                            _Capture({"data": [{"b64_json": base64.b64encode(truncated).decode()}]}))
        out = provider.generate("edit", image_url=str(base))
        assert out["success"] is False

    def test_disallowed_format_rejected(self, provider, monkeypatch, tmp_path):
        base = _write_png(tmp_path / "base.png", (255, 0, 0))
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (0, 255, 0)).save(buf, "GIF")
        monkeypatch.setattr(urllib.request, "urlopen",
                            _Capture({"data": [{"b64_json": base64.b64encode(buf.getvalue()).decode()}]}))
        out = provider.generate("edit", image_url=str(base))
        assert out["success"] is False

    def test_valid_png_succeeds(self, provider, monkeypatch, tmp_path):
        base = _write_png(tmp_path / "base.png", (255, 0, 0))
        monkeypatch.setattr(urllib.request, "urlopen",
                            _Capture({"data": [{"b64_json": base64.b64encode(_png_bytes((0, 255, 0))).decode()}]}))
        out = provider.generate("edit", image_url=str(base))
        assert out["success"] is True, out


# ---------------------------------------------------------------------------
# B3 — exact-channel outside-mask counter (incl. alpha), no resize
# ---------------------------------------------------------------------------


class TestB3ExactChannels:
    def test_low_delta_blue_counted(self, plugin):
        from PIL import Image

        base = Image.new("RGB", (2, 1))
        base.putpixel((0, 0), (0, 0, 0))
        base.putpixel((1, 0), (10, 10, 10))
        out = Image.new("RGB", (2, 1))
        out.putpixel((0, 0), (0, 0, 1))   # outside: differs by 1 in blue only
        out.putpixel((1, 0), (10, 10, 10))
        buf = io.BytesIO(); out.save(buf, "PNG")
        mask = Image.new("L", (2, 1), 255); mask.putpixel((0, 0), 0)
        assert plugin._outside_mask_diff_count(buf.getvalue(), base, mask) == 1

    def test_alpha_only_difference_counted(self, plugin):
        from PIL import Image

        base = Image.new("RGBA", (2, 1))
        base.putpixel((0, 0), (50, 50, 50, 255))
        base.putpixel((1, 0), (50, 50, 50, 255))
        out = Image.new("RGBA", (2, 1))
        out.putpixel((0, 0), (50, 50, 50, 0))  # outside: alpha-only change
        out.putpixel((1, 0), (50, 50, 50, 255))
        buf = io.BytesIO(); out.save(buf, "PNG")
        mask = Image.new("L", (2, 1), 255); mask.putpixel((0, 0), 0)
        assert plugin._outside_mask_diff_count(buf.getvalue(), base, mask) == 1

    def test_dimension_mismatch_hard_error(self, plugin):
        from PIL import Image

        base = Image.new("RGB", (2, 2), (0, 0, 0))
        out = Image.new("RGB", (3, 3), (0, 0, 0))
        buf = io.BytesIO(); out.save(buf, "PNG")
        mask = Image.new("L", (2, 2), 255)
        with pytest.raises(ValueError):
            plugin._outside_mask_diff_count(buf.getvalue(), base, mask)

    def test_composite_rejects_candidate_size_mismatch(self, plugin):
        from PIL import Image

        base = Image.new("RGB", (64, 64), (0, 0, 0))
        cand = Image.new("RGB", (32, 32), (255, 255, 255))
        mask = Image.new("L", (64, 64), 255); mask.putpixel((0, 0), 0)
        with pytest.raises(ValueError):
            plugin._composite_masked(cand, base, mask)


# ---------------------------------------------------------------------------
# B4 — resource bounds
# ---------------------------------------------------------------------------


class TestB4Bounds:
    def test_oversized_file_rejected(self, provider, plugin, intercept, tmp_path):
        big = tmp_path / "big.png"
        big.write_bytes(b"x" * (plugin._MAX_FETCH_BYTES + 1))
        out = provider.generate("edit", image_url=str(big))
        assert out["success"] is False
        assert out["error_type"] == "invalid_argument"

    def test_oversized_data_url_rejected(self, provider, plugin):
        payload = base64.b64encode(b"x" * (plugin._MAX_FETCH_BYTES + 1)).decode()
        out = provider.generate("edit", image_url="data:image/png;base64," + payload)
        assert out["success"] is False
        assert out["error_type"] == "invalid_argument"

    def test_oversized_output_rejected(self, provider, plugin, monkeypatch, tmp_path):
        base = _write_png(tmp_path / "base.png", (255, 0, 0))
        huge = b"x" * (plugin._MAX_FETCH_BYTES + 10)
        monkeypatch.setattr(urllib.request, "urlopen",
                            _Capture({"data": [{"b64_json": base64.b64encode(huge).decode()}]}))
        out = provider.generate("edit", image_url=str(base))
        assert out["success"] is False

    def test_many_pixels_source_rejected_without_oom(self, plugin):
        # A tiny-on-disk 20000x20000 1-bit PNG would expand to 400M pixels; the
        # header budget must reject it without a full decode/OOM.
        from PIL import Image

        im = Image.new("1", (20000, 20000), 0)
        buf = io.BytesIO(); im.save(buf, "PNG")
        with pytest.raises(ValueError):
            plugin._open_bounded(buf.getvalue(), max_bytes=plugin._MAX_SOURCE_RAW_BYTES,
                                 max_pixels=plugin._MAX_SOURCE_PIXELS, label="source image")

    def test_fit_size_extreme_aspect_within_caps(self, plugin):
        W, H = plugin._fit_size(65536, 1)
        assert W * H <= plugin._RE_EMIT_MAX_PIXELS
        assert W >= plugin._RE_EMIT_MIN_SIDE and H >= plugin._RE_EMIT_MIN_SIDE

    def test_fit_size_normal_within_caps(self, plugin):
        W, H = plugin._fit_size(6000, 4000)
        assert W * H <= plugin._RE_EMIT_MAX_PIXELS
        assert (W % 32 == 0) and (H % 32 == 0)

    def test_to_png_and_size_never_exceeds_cap(self, plugin):
        from PIL import Image

        im = Image.new("RGB", (65536, 1), (1, 2, 3))
        buf = io.BytesIO(); im.save(buf, "PNG")
        _, size = plugin._to_png_and_size(buf.getvalue())
        w, h = (int(x) for x in size.split("x"))
        assert w * h <= plugin._RE_EMIT_MAX_PIXELS

    def test_bounded_file_returns_bytes(self, plugin, tmp_path):
        p = tmp_path / "small.png"
        p.write_bytes(_png_bytes((1, 2, 3), size=(32, 32)))
        assert plugin._load_image_bytes(str(p)) == p.read_bytes()


# ---------------------------------------------------------------------------
# Secondary — router mask-only, mode contract, refs-only cap
# ---------------------------------------------------------------------------


class _FakeEditHandler:
    def __init__(self, path, body, headers=None):
        self.path = path
        self.rfile = io.BytesIO(body)
        self.headers = headers if headers is not None else {"Content-Length": str(len(body))}
        self.wfile = io.BytesIO()
        self.responses = []

    def _json(self, code, obj, extra=None):
        self.responses.append({"code": code, "obj": obj})

    def send_response(self, code, message=None):
        self._status = code

    def send_header(self, key, value):
        pass

    def end_headers(self):
        pass


class TestSecondary:
    def test_router_mask_only_empty_refs_rejected(self, router):
        v = router._pc_edit_payload_error
        mask = base64.b64encode(b"maskbytes").decode()
        assert v("/v1/images/edits", {"mask_b64": mask}) is not None
        assert v("/v1/images/edits", {"reference_b64_list": [], "mask_b64": mask}) is not None
        # with a real base it is fine
        base = base64.b64encode(b"baseimage").decode()
        assert v("/v1/images/edits", {"image_b64": base, "mask_b64": mask}) is None

    def test_schema_unknown_mode_hidden(self, image_tool, monkeypatch):
        monkeypatch.setattr(image_tool, "_active_image_capabilities", lambda: {
            "modalities": ["text", "image"], "max_reference_images": 3,
            "supports_upscale": False, "mask_modes": ["totally-unknown"],
        })
        props = image_tool._build_dynamic_image_schema()["parameters"]["properties"]
        assert "mask_image_url" not in props

    def test_declared_mask_modes_filters_unknown(self, image_tool):
        assert image_tool._declared_mask_modes({"mask_modes": ["post_composite"]}) == ["post_composite"]
        assert image_tool._declared_mask_modes({"mask_modes": ["post_composite", "bogus"]}) == ["post_composite"]
        assert image_tool._declared_mask_modes({"mask_modes": ["bogus"]}) == []
        assert image_tool._declared_mask_modes({"mask_modes": "post_composite"}) == []
        assert image_tool._declared_mask_modes({}) == []

    def test_refs_only_over_four_rejected(self, provider, intercept, tmp_path):
        five = [_write_png(tmp_path / f"r{i}.png", (0, 0, 255)) for i in range(5)]
        out = provider.generate("edit", reference_image_urls=[str(r) for r in five])
        assert out["success"] is False
        assert out["error_type"] == "invalid_argument"
        assert intercept.calls == []

    def test_refs_only_four_accepted(self, provider, monkeypatch, tmp_path):
        four = [_write_png(tmp_path / f"r{i}.png", (10 * i, 0, 255)) for i in range(4)]
        monkeypatch.setattr(urllib.request, "urlopen",
                            _Capture({"data": [{"b64_json": base64.b64encode(_png_bytes((0, 255, 0))).decode()}]}))
        out = provider.generate("edit", reference_image_urls=[str(r) for r in four])
        assert out["success"] is True, out
        assert out["source_image_count"] == 4
