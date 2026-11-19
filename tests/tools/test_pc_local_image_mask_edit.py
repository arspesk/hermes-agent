"""Masked-edit + 4-source cap tests for the pc-local image provider (staged).

These tests exercise the *staged* pc-local plugin, pc-ai-router and core
``image_generation_tool`` through ``PC_LOCAL_PLUGIN_PATH`` / ``PC_AI_ROUTER_PATH``
/ ``PC_IMAGE_TOOL_PATH`` overrides (defaults: the live installed files). The
same file is run against the immutable ``before`` snapshots to produce RED.

Coverage (all fail-first against the pre-change snapshots):
  * capabilities advertise max_reference_images=3 + mask_modes=["post_composite"]
  * dynamic schema exposes mask_image_url only for a mask-capable provider and
    caps reference_image_urls at 3 (base + 3 refs = 4 total, no off-by-one)
  * base + 3 refs accepted (4 multipart image[] parts); base + 4 refs rejected
    before any I/O
  * mask requires a base; mask dimension mismatch / invalid / empty / full
    masks rejected before any I/O
  * no-mask behaviour unchanged (no mask keys, no mask part)
  * local post-composite: unmasked pixels are byte-identical to the base
  * malformed backend payload (non-base64) rejected, never written
  * router validates mask_b64 (strict) and rejects mask-without-base before
    probe/wake, and emits a multipart ``mask`` part for a valid mask
"""

from __future__ import annotations

import base64
import hashlib
import importlib.machinery
import importlib.util
import io
import json
import logging
import logging.handlers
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


class _NullRotatingFileHandler(logging.Handler):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def emit(self, record):
        pass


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
            original = logging.handlers.RotatingFileHandler
            logging.handlers.RotatingFileHandler = _NullRotatingFileHandler
            try:
                loader.exec_module(module)
            finally:
                logging.handlers.RotatingFileHandler = original
        else:
            loader.exec_module(module)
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
    return _load(PLUGIN_PATH, "pc_local_mask_under_test")


@pytest.fixture
def router():
    return _load(ROUTER_PATH, "pc_router_mask_under_test", null_rotating=True)


@pytest.fixture
def image_tool():
    return _load(IMAGE_TOOL_PATH, "pc_image_tool_under_test")


@pytest.fixture
def provider(plugin):
    return plugin.PCLocalImageGenProvider()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _png_bytes(color=(0, 255, 0), size=(64, 64), mode="RGB") -> bytes:
    from PIL import Image

    im = Image.new(mode, size, color)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def _write_png(path: Path, color, size=(64, 64)) -> Path:
    path.write_bytes(_png_bytes(color, size))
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
        # A REAL decodable PNG (B2): junk/FAKE positive fixtures are no longer
        # permitted by the provider's output validation.
        self.payload = payload if payload is not None else {
            "data": [{"b64_json": base64.b64encode(_png_bytes((0, 255, 0), (64, 64))).decode()}]
        }

    def __call__(self, request, timeout=None, **_kwargs):
        self.calls.append(
            {
                "url": getattr(request, "full_url", str(request)),
                "data": getattr(request, "data", b""),
                "headers": dict(getattr(request, "headers", {}) or {}),
            }
        )
        return _FakeResponse(self.payload)


@pytest.fixture
def intercept(monkeypatch):
    capture = _Capture()
    monkeypatch.setattr(urllib.request, "urlopen", capture)
    return capture


def _body_json(capture: _Capture, index: int = 0) -> dict[str, Any]:
    return json.loads(capture.calls[index]["data"].decode())


def _raw_multipart(body: bytes, content_type: str) -> list[dict[str, Any]]:
    boundary = content_type.split("boundary=", 1)[1].strip().strip('"')
    delimiter = b"--" + boundary.encode()
    parts: list[dict[str, Any]] = []
    for raw in body.split(delimiter):
        if raw in (b"", b"--", b"--\r\n") or raw.startswith(b"--"):
            continue
        raw = raw.lstrip(b"\r\n")
        header_blob, _, data = raw.partition(b"\r\n\r\n")
        if data.endswith(b"\r\n"):
            data = data[:-2]
        header = header_blob.decode("utf8", "replace")
        name = re.search(r'name="([^"]*)"', header)
        filename = re.search(r'filename="([^"]*)"', header)
        parts.append(
            {
                "name": name.group(1) if name else None,
                "filename": filename.group(1) if filename else None,
                "data": data,
            }
        )
    return parts


def _file_parts(body: bytes, content_type: str) -> list[dict[str, Any]]:
    return [p for p in _raw_multipart(body, content_type) if p["filename"] is not None]


def _b64_png(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


# ---------------------------------------------------------------------------
# Capability + schema contract
# ---------------------------------------------------------------------------


class TestMaskCapability:
    def test_capabilities_advertise_mask_and_refs(self, provider):
        caps = provider.capabilities()
        assert "image" in caps["modalities"]
        assert caps["max_reference_images"] == 3, "base + 3 refs = 4-source total"
        assert caps["mask_modes"] == ["post_composite"], (
            "masked editing must be advertised as a local post-composite, "
            "not as model inpainting"
        )

    def test_schema_exposes_mask_and_caps_refs(self, image_tool, provider, monkeypatch):
        from agent import image_gen_registry as reg
        from hermes_cli import plugins as plugins_module

        reg.register_provider(provider)
        monkeypatch.setattr(plugins_module, "_ensure_plugins_discovered", lambda *a, **k: None)
        monkeypatch.setattr(image_tool, "_read_configured_image_provider", lambda: "pc-local")
        monkeypatch.setattr(image_tool, "_read_configured_image_model", lambda: None)

        props = image_tool._build_dynamic_image_schema()["parameters"]["properties"]
        assert "image_url" in props
        assert props["reference_image_urls"]["maxItems"] == 3
        assert "mask_image_url" in props, "a mask-capable provider must surface mask_image_url"

    def test_schema_hides_mask_for_non_mask_provider(self, image_tool, monkeypatch):
        from agent.image_gen_provider import ImageGenProvider

        class _NoMask(ImageGenProvider):
            @property
            def name(self) -> str:
                return "pc-local"

            def capabilities(self):
                return {"modalities": ["text", "image"], "max_reference_images": 3}

            def generate(self, prompt, aspect_ratio="landscape", **_kw):
                return {"success": True, "image": "x", "modality": "image",
                        "provider": self.name, "model": "", "prompt": prompt,
                        "aspect_ratio": aspect_ratio}

        from agent import image_gen_registry as reg
        from hermes_cli import plugins as plugins_module

        reg.register_provider(_NoMask())
        monkeypatch.setattr(plugins_module, "_ensure_plugins_discovered", lambda *a, **k: None)
        monkeypatch.setattr(image_tool, "_read_configured_image_provider", lambda: "pc-local")
        monkeypatch.setattr(image_tool, "_read_configured_image_model", lambda: None)

        props = image_tool._build_dynamic_image_schema()["parameters"]["properties"]
        assert "mask_image_url" not in props

    def test_schema_no_mask_for_fal_like_caps(self, image_tool, monkeypatch):
        # The in-tree FAL path declares no mask_modes, so no mask arg appears
        # and reference_image_urls still reflects max_reference_images.
        monkeypatch.setattr(image_tool, "_active_image_capabilities", lambda: {
            "modalities": ["text", "image"],
            "max_reference_images": 9,
            "supports_upscale": True,
        })
        props = image_tool._build_dynamic_image_schema()["parameters"]["properties"]
        assert "mask_image_url" not in props
        assert props["reference_image_urls"]["maxItems"] == 9


# ---------------------------------------------------------------------------
# Source cap: base + 3 refs = 4, reject the 5th before I/O
# ---------------------------------------------------------------------------


class TestSourceCap:
    def test_base_plus_three_refs_four_parts(self, provider, router, intercept, tmp_path):
        base = _write_png(tmp_path / "base.png", (255, 0, 0))
        refs = [_write_png(tmp_path / f"r{i}.png", (0, 0, 255)) for i in range(3)]
        result = provider.generate(
            "edit", image_url=str(base),
            reference_image_urls=[str(r) for r in refs],
        )
        assert result.get("success") is True, result
        assert result["source_image_count"] == 4
        assert result["reference_image_count"] == 3

        body = _body_json(intercept)
        assert len(body.get("reference_b64_list") or []) == 3
        router_body, headers = router._pc_body("/v1/images/edits", body)
        files = _file_parts(router_body, headers["Content-Type"])
        assert [f["filename"] for f in files] == [
            "image.png", "image_1.png", "image_2.png", "image_3.png",
        ]

    def test_base_plus_four_refs_rejected_before_io(self, provider, intercept, tmp_path):
        base = _write_png(tmp_path / "base.png", (255, 0, 0))
        refs = [_write_png(tmp_path / f"r{i}.png", (0, 0, 255)) for i in range(4)]
        result = provider.generate(
            "edit", image_url=str(base),
            reference_image_urls=[str(r) for r in refs],
        )
        assert result.get("success") is False
        assert result.get("error_type") == "invalid_argument"
        assert intercept.calls == [], "5th source must fail before any HTTP request"

    def test_refs_only_four_accepted_five_rejected(self, provider, intercept, tmp_path):
        four = [_write_png(tmp_path / f"r{i}.png", (0, 0, 255)) for i in range(4)]
        ok = provider.generate("edit", reference_image_urls=[str(r) for r in four])
        assert ok.get("success") is True, ok

        intercept.calls.clear()
        five = [_write_png(tmp_path / f"f{i}.png", (0, 255, 0)) for i in range(5)]
        bad = provider.generate("edit", reference_image_urls=[str(r) for r in five])
        assert bad.get("success") is False
        assert bad.get("error_type") == "invalid_argument"
        assert intercept.calls == []


# ---------------------------------------------------------------------------
# Mask validation before I/O
# ---------------------------------------------------------------------------


class TestMaskValidation:
    def test_mask_requires_base(self, provider, intercept, tmp_path):
        mask = tmp_path / "mask.png"
        mask.write_bytes(_mask_png_bytes())
        result = provider.generate("edit", mask_image_url=str(mask))
        assert result.get("success") is False
        assert result.get("error_type") == "invalid_argument"
        assert intercept.calls == []

    def test_blank_mask_rejected(self, provider, intercept, tmp_path):
        base = _write_png(tmp_path / "base.png", (255, 0, 0))
        result = provider.generate("edit", image_url=str(base), mask_image_url="   ")
        assert result.get("success") is False
        assert result.get("error_type") == "invalid_argument"
        assert intercept.calls == []

    def test_mask_dimension_mismatch_rejected(self, provider, intercept, tmp_path):
        base = _write_png(tmp_path / "base.png", (255, 0, 0), size=(64, 64))
        mask = tmp_path / "mask.png"
        mask.write_bytes(_mask_png_bytes(size=(32, 32), box=(8, 8, 24, 24)))
        result = provider.generate("edit", image_url=str(base), mask_image_url=str(mask))
        assert result.get("success") is False
        assert result.get("error_type") == "invalid_argument"
        assert intercept.calls == []

    def test_empty_mask_rejected(self, provider, intercept, tmp_path):
        base = _write_png(tmp_path / "base.png", (255, 0, 0))
        mask = tmp_path / "mask.png"
        mask.write_bytes(_mask_png_bytes(box=(16, 16, 16, 16)))  # all black
        result = provider.generate("edit", image_url=str(base), mask_image_url=str(mask))
        assert result.get("success") is False
        assert result.get("error_type") == "invalid_argument"
        assert intercept.calls == []

    def test_full_mask_rejected(self, provider, intercept, tmp_path):
        base = _write_png(tmp_path / "base.png", (255, 0, 0))
        mask = tmp_path / "mask.png"
        mask.write_bytes(_mask_png_bytes(box=(0, 0, 64, 64)))  # all white
        result = provider.generate("edit", image_url=str(base), mask_image_url=str(mask))
        assert result.get("success") is False
        assert result.get("error_type") == "invalid_argument"
        assert intercept.calls == []

    def test_invalid_mask_bytes_rejected(self, provider, intercept, tmp_path):
        base = _write_png(tmp_path / "base.png", (255, 0, 0))
        mask = tmp_path / "mask.png"
        mask.write_bytes(b"definitely not an image")
        result = provider.generate("edit", image_url=str(base), mask_image_url=str(mask))
        assert result.get("success") is False
        assert result.get("error_type") == "invalid_argument"
        assert intercept.calls == []


# ---------------------------------------------------------------------------
# Post-composite + no-mask behaviour
# ---------------------------------------------------------------------------


class TestPostComposite:
    def test_unmasked_pixels_equal_base(self, provider, monkeypatch, tmp_path):
        from PIL import Image

        base = _write_png(tmp_path / "base.png", (255, 0, 0))
        mask = tmp_path / "mask.png"
        mask.write_bytes(_mask_png_bytes(box=(16, 16, 48, 48)))

        candidate = _png_bytes((0, 255, 0))
        payload = {"data": [{"b64_json": base64.b64encode(candidate).decode()}]}
        capture = _Capture(payload)
        monkeypatch.setattr(urllib.request, "urlopen", capture)

        result = provider.generate("edit", image_url=str(base), mask_image_url=str(mask))
        assert result.get("success") is True, result
        assert result.get("mask_mode") == "post_composite"
        assert result.get("mask_applied") is True
        assert result.get("mask_backend_part_sent") is False, (
            "the mask must not be sent to a backend that cannot honor it"
        )
        assert result.get("mask_outside_pixel_diff_count") == 0

        # The mask is never forwarded upstream in the post-composite path.
        body = _body_json(capture)
        assert "mask_b64" not in body

        out = Image.open(result["image"]).convert("RGB")
        assert out.getpixel((2, 2)) == (255, 0, 0), "outside mask = exact base"
        assert out.getpixel((32, 32)) == (0, 255, 0), "inside mask = candidate"

    def test_no_mask_unchanged(self, provider, intercept, tmp_path):
        base = _write_png(tmp_path / "base.png", (255, 0, 0))
        result = provider.generate("edit", image_url=str(base))
        assert result.get("success") is True, result
        assert "mask_mode" not in result
        assert "mask_applied" not in result
        body = _body_json(intercept)
        assert "mask_b64" not in body

    def test_malformed_backend_payload_rejected(self, provider, monkeypatch, tmp_path):
        base = _write_png(tmp_path / "base.png", (255, 0, 0))
        payload = {"data": [{"b64_json": "!!!not-base64!!!"}]}
        monkeypatch.setattr(urllib.request, "urlopen", _Capture(payload))
        result = provider.generate("edit", image_url=str(base))
        assert result.get("success") is False


# ---------------------------------------------------------------------------
# Core dispatch threading
# ---------------------------------------------------------------------------


class TestDispatchThreading:
    class _Recorder(ImageGenProvider):
        def __init__(self, mask_modes):
            self._mask_modes = mask_modes
            self.seen: dict[str, Any] = {}

        @property
        def name(self):
            return "pc-local"

        def capabilities(self):
            caps = {"modalities": ["text", "image"], "max_reference_images": 3}
            if self._mask_modes:
                caps["mask_modes"] = self._mask_modes
            return caps

        def generate(self, prompt, aspect_ratio="landscape", **kwargs):
            self.seen = kwargs
            return {"success": True, "image": "x", "modality": "image",
                    "provider": "pc-local", "model": kwargs.get("model", ""),
                    "prompt": prompt, "aspect_ratio": aspect_ratio}

    def _prep(self, image_tool, monkeypatch, recorder):
        from agent import image_gen_registry as reg
        from hermes_cli import plugins as plugins_module

        reg.register_provider(recorder)
        monkeypatch.setattr(plugins_module, "_ensure_plugins_discovered", lambda *a, **k: None)
        monkeypatch.setattr(image_tool, "_read_configured_image_provider", lambda: "pc-local")
        monkeypatch.setattr(image_tool, "_read_configured_image_model", lambda: None)

    def test_mask_forwarded_to_capable_provider(self, image_tool, monkeypatch):
        rec = self._Recorder(["post_composite"])
        self._prep(image_tool, monkeypatch, rec)
        image_tool._dispatch_to_plugin_provider(
            "edit", "square", image_url="base.png", mask_image_url="mask.png")
        assert rec.seen.get("mask_image_url") == "mask.png"

    def test_mask_not_forwarded_to_incapable_provider(self, image_tool, monkeypatch):
        rec = self._Recorder([])
        self._prep(image_tool, monkeypatch, rec)
        image_tool._dispatch_to_plugin_provider(
            "edit", "square", image_url="base.png", mask_image_url="mask.png")
        assert "mask_image_url" not in rec.seen

    def test_handler_threads_mask_end_to_end(self, image_tool, plugin, monkeypatch, tmp_path):
        from agent import image_gen_registry as reg
        from hermes_cli import plugins as plugins_module

        reg.register_provider(plugin.PCLocalImageGenProvider())
        monkeypatch.setattr(plugins_module, "_ensure_plugins_discovered", lambda *a, **k: None)
        monkeypatch.setattr(image_tool, "_read_configured_image_provider", lambda: "pc-local")
        monkeypatch.setattr(image_tool, "_read_configured_image_model", lambda: None)

        base = _write_png(tmp_path / "base.png", (255, 0, 0))
        mask = tmp_path / "mask.png"
        mask.write_bytes(_mask_png_bytes())
        candidate = _png_bytes((0, 255, 0))
        monkeypatch.setattr(
            urllib.request, "urlopen",
            _Capture({"data": [{"b64_json": base64.b64encode(candidate).decode()}]}),
        )

        out = json.loads(image_tool._handle_image_generate(
            {"prompt": "edit", "image_url": str(base), "mask_image_url": str(mask)}))
        assert out.get("success") is True, out
        assert out.get("mask_mode") == "post_composite"
        assert out.get("mask_outside_pixel_diff_count") == 0


# ---------------------------------------------------------------------------
# Router mask plumbing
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


class _FakePCResponse:
    status = 200

    def read(self, *args):
        return b"{}"

    def read1(self, n):
        return b""

    def getheader(self, name, default=None):
        return default


class _FakePCConnection:
    def __init__(self, *args, **kwargs):
        self.host = args[0] if args else "?"

    def request(self, *args, **kwargs):
        pass

    def getresponse(self):
        return _FakePCResponse()

    def close(self):
        pass


@pytest.fixture
def pc_guard(router, monkeypatch):
    calls = {"probe": 0, "ensure": 0}

    def _probe(*a, **k):
        calls["probe"] += 1
        return "ready"

    def _ensure(*a, **k):
        calls["ensure"] += 1
        return "ready"

    monkeypatch.setattr(router, "probe_pc", _probe)
    monkeypatch.setattr(router, "ensure_pc", _ensure)
    monkeypatch.setattr(router.http.client, "HTTPConnection", _FakePCConnection)
    return calls


class TestRouterMask:
    def test_validator_accepts_valid_and_rejects_bad_mask(self, router, tmp_path):
        base = _write_png(tmp_path / "base.png", (255, 0, 0))
        valid = _b64_png(base)
        good_mask = base64.b64encode(b"MASKPIXELS").decode()
        v = router._pc_edit_payload_error
        assert v("/v1/images/edits", {"image_b64": valid, "mask_b64": good_mask}) is None
        assert v("/v1/images/edits", {"image_b64": valid, "mask_b64": ""}) is not None
        assert v("/v1/images/edits", {"image_b64": valid, "mask_b64": "!!!"}) is not None
        assert v("/v1/images/edits", {"mask_b64": good_mask}) is not None, (
            "a mask without a base image must be rejected"
        )

    def test_bad_mask_gets_http400_before_pc(self, router, pc_guard, tmp_path):
        base = _write_png(tmp_path / "base.png", (255, 0, 0))
        body = json.dumps({
            "model": "qwen-image-2.1",
            "image_b64": _b64_png(base),
            "mask_b64": "!!!bad!!!",
        }).encode()
        handler = _FakeEditHandler("/v1/images/edits", body)
        handler._forward = types.MethodType(router.Handler._forward, handler)
        router.Handler.do_POST(handler)
        assert handler.responses and handler.responses[-1]["code"] == 400
        assert pc_guard["probe"] == 0
        assert pc_guard["ensure"] == 0

    def test_router_emits_mask_multipart(self, router, tmp_path):
        base = _write_png(tmp_path / "base.png", (255, 0, 0))
        mask_bytes = b"MASKPIXELS"
        body, headers = router._pc_body(
            "/v1/images/edits",
            {"image_b64": _b64_png(base),
             "mask_b64": base64.b64encode(mask_bytes).decode()},
        )
        masks = [p for p in _raw_multipart(body, headers["Content-Type"]) if p["name"] == "mask"]
        assert len(masks) == 1
        assert masks[0]["data"] == mask_bytes
