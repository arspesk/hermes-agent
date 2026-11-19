"""Input-contract tests for the pc-local image-edit provider and pc-ai-router.

Audit scope (general-purpose local image editing repair): the installed
stable-diffusion.cpp server at commit ``c92d73c`` reads *every* multipart
``image[]`` part on ``POST /v1/images/edits`` — the first becomes the
``init_image`` and every part becomes a reference (``routes_openai.cpp``,
``build_openai_edit_request``). The pc-local provider must therefore forward
the base image plus every supplementary reference, in order, with no silent
truncation; the router must translate them into repeated ``image[]`` parts.

These tests drive the real ``provider.generate`` and the real router
``_pc_body`` with intercepted network I/O, and exercise the provider -> router
boundary (the JSON the provider emits is fed straight into ``_pc_body``).

The installed file paths are overridable through ``PC_LOCAL_PLUGIN_PATH`` /
``PC_AI_ROUTER_PATH`` so the RED baseline can be run against the frozen
pre-task snapshot in ``/tmp/general-image-edit-snapshot``.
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

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Installed asset locations. Defaults are the live files; env overrides let the
# RED baseline point at the frozen pre-task snapshot.
PLUGIN_PATH = Path(
    os.environ.get("PC_LOCAL_PLUGIN_PATH")
    or (Path.home() / ".hermes" / "plugins" / "image_gen" / "pc-local" / "__init__.py")
)
ROUTER_PATH = Path(
    os.environ.get("PC_AI_ROUTER_PATH")
    or (Path.home() / ".hermes" / "scripts" / "pc_ai_router.py")
)

# ci-env: these load the DEPLOYED user plugin / router from ~/.hermes, which a CI checkout does not have.
# Skip cleanly when they are absent; on the live tree they run in full.
pytestmark.append(pytest.mark.skipif(
    not PLUGIN_PATH.exists() or not ROUTER_PATH.exists(),
    reason=f"deployed pc-local assets not present ({PLUGIN_PATH}, {ROUTER_PATH}); set PC_LOCAL_PLUGIN_PATH / PC_AI_ROUTER_PATH",
))

POSTER = Path("/tmp/image-edit-audit-poster.png")  # red square
REFERENCE = Path("/tmp/image-edit-audit-reference.png")  # blue square

_MODULE_CACHE: dict[str, Any] = {}


def _unique_name(prefix: str, path: Path) -> str:
    return f"{prefix}_{hashlib.sha1(str(path).encode()).hexdigest()[:10]}"


def _load_plugin(path: Path):
    key = f"plugin:{path}"
    if key not in _MODULE_CACHE:
        name = _unique_name("pc_local_under_test", path)
        loader = importlib.machinery.SourceFileLoader(name, str(path))
        spec = importlib.util.spec_from_loader(name, loader)
        module = importlib.util.module_from_spec(spec)
        loader.exec_module(module)
        _MODULE_CACHE[key] = module
    return _MODULE_CACHE[key]


class _NullRotatingFileHandler(logging.Handler):
    """Stand-in for RotatingFileHandler so importing the router never opens
    the operator's real ~/.hermes/logs/pc-ai-router.log."""

    def __init__(self, *args, **kwargs):
        super().__init__()

    def emit(self, record):
        pass


def _load_router(path: Path):
    key = f"router:{path}"
    if key not in _MODULE_CACHE:
        name = _unique_name("pc_router_under_test", path)
        loader = importlib.machinery.SourceFileLoader(name, str(path))
        spec = importlib.util.spec_from_loader(name, loader)
        module = importlib.util.module_from_spec(spec)
        original = logging.handlers.RotatingFileHandler
        logging.handlers.RotatingFileHandler = _NullRotatingFileHandler
        try:
            loader.exec_module(module)
        finally:
            logging.handlers.RotatingFileHandler = original
        _MODULE_CACHE[key] = module
    return _MODULE_CACHE[key]


@pytest.fixture(autouse=True)
def _reset_image_registry():
    from agent import image_gen_registry

    image_gen_registry._reset_for_tests()
    yield
    image_gen_registry._reset_for_tests()


@pytest.fixture
def plugin():
    return _load_plugin(PLUGIN_PATH)


@pytest.fixture
def router():
    return _load_router(ROUTER_PATH)


@pytest.fixture
def provider(plugin):
    return plugin.PCLocalImageGenProvider()


def _canned_png_b64(size=(64, 64), color=(0, 255, 0)) -> str:
    """base64 of a real, decodable PNG for canned backend responses (B2)."""
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


class _FakeResponse:
    def __init__(self, payload: dict[str, Any]):
        self._body = json.dumps(payload).encode()

    def read(self, *_args, **_kwargs) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


class _Capture:
    """Records urlopen calls and returns a canned success payload."""

    def __init__(self, payload: Optional[dict[str, Any]] = None):
        self.calls: list[dict[str, Any]] = []
        # A REAL decodable PNG (B2): the provider now validates every backend
        # artifact as an image, so a junk/FAKE positive fixture is rejected.
        self.payload = payload if payload is not None else {
            "data": [{"b64_json": _canned_png_b64()}]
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


def _b64_png(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def _center_rgb(png_bytes: bytes):
    from PIL import Image

    im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    return im.getpixel((im.size[0] // 2, im.size[1] // 2))


def _parse_multipart(body: bytes, content_type: str) -> list[dict[str, Any]]:
    boundary = content_type.split("boundary=", 1)[1].strip().strip('"')
    delimiter = b"--" + boundary.encode()
    parts: list[dict[str, Any]] = []
    for raw in body.split(delimiter):
        if raw in (b"", b"--", b"--\r\n"):
            continue
        if raw.startswith(b"--"):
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
    return [p for p in _parse_multipart(body, content_type) if p["filename"] is not None]


# ---------------------------------------------------------------------------
# Capability truthfulness
# ---------------------------------------------------------------------------


class TestCapabilities:
    def test_declares_multi_reference_and_no_mask(self, provider):
        caps = provider.capabilities()
        assert "image" in caps["modalities"], "edit modality must be advertised"
        assert int(caps.get("max_reference_images") or 0) >= 2, (
            "installed sd-server accepts repeated image[] parts; the provider "
            "must advertise multi-image editing (core schema only surfaces "
            "reference_image_urls when max_reference_images > 1)"
        )
        # No mask support is wired into the core image_generate schema, so the
        # provider must not advertise one.
        assert "mask" not in caps
        assert "supports_mask" not in caps

    def test_capabilities_drive_tool_schema(self, plugin, provider, monkeypatch):
        from agent import image_gen_registry as reg
        from hermes_cli import plugins as plugins_module
        from tools import image_generation_tool as image_tool

        reg.register_provider(provider)
        monkeypatch.setattr(plugins_module, "_ensure_plugins_discovered", lambda *a, **k: None)
        monkeypatch.setattr(image_tool, "_read_configured_image_provider", lambda: "pc-local")
        monkeypatch.setattr(image_tool, "_read_configured_image_model", lambda: None)

        schema = image_tool._build_dynamic_image_schema()
        props = schema["parameters"]["properties"]
        assert "image_url" in props
        assert "reference_image_urls" in props, (
            "a truthful max_reference_images must make the core tool surface "
            "reference_image_urls"
        )
        assert props["reference_image_urls"]["maxItems"] == int(
            provider.capabilities()["max_reference_images"]
        )


# ---------------------------------------------------------------------------
# provider -> router boundary
# ---------------------------------------------------------------------------


class TestMultiReferenceBoundary:
    def test_two_color_sources_both_reach_router_multipart(self, provider, router, intercept):
        result = provider.generate(
            "recolor these", image_url=str(POSTER), reference_image_urls=[str(REFERENCE)]
        )
        assert result.get("success") is True, result

        assert len(intercept.calls) == 1
        assert intercept.calls[0]["url"].endswith("/v1/images/edits")
        body = _body_json(intercept)

        assert "image_b64" in body
        assert body.get("reference_b64_list"), (
            "the supplementary reference must be forwarded, not dropped"
        )
        assert len(body["reference_b64_list"]) == 1

        router_body, headers = router._pc_body("/v1/images/edits", body)
        files = _file_parts(router_body, headers["Content-Type"])
        assert [f["filename"] for f in files] == ["image.png", "image_1.png"], (
            "each source must be a distinct, ordered multipart image[] part"
        )
        assert _center_rgb(files[0]["data"]) == (255, 0, 0), "base part must be the red poster"
        assert _center_rgb(files[1]["data"]) == (0, 0, 255), "reference part must be the blue square"

    def test_reference_only_two_images(self, provider, router, intercept):
        result = provider.generate(
            "blend", reference_image_urls=[str(POSTER), str(REFERENCE)]
        )
        assert result.get("success") is True, result
        body = _body_json(intercept)
        assert "image_b64" in body
        assert len(body.get("reference_b64_list") or []) == 1

        router_body, headers = router._pc_body("/v1/images/edits", body)
        files = _file_parts(router_body, headers["Content-Type"])
        assert [f["filename"] for f in files] == ["image.png", "image_1.png"]
        assert _center_rgb(files[0]["data"]) == (255, 0, 0)
        assert _center_rgb(files[1]["data"]) == (0, 0, 255)

    def test_duplicates_deduped_deterministically(self, provider, router, intercept):
        result = provider.generate(
            "edit", image_url=str(POSTER), reference_image_urls=[str(POSTER), str(REFERENCE)]
        )
        assert result.get("success") is True, result
        body = _body_json(intercept)
        refs = body.get("reference_b64_list") or []
        assert len(refs) == 1, "duplicate source must be collapsed deterministically"
        assert base64.b64decode(refs[0]) == REFERENCE.read_bytes() or _center_rgb(
            base64.b64decode(refs[0])
        ) == (0, 0, 255)

    def test_metadata_reports_counts_without_fidelity_claims(self, provider, intercept):
        result = provider.generate(
            "edit", image_url=str(POSTER), reference_image_urls=[str(REFERENCE)]
        )
        assert result.get("success") is True
        # Existing fields preserved.
        for key in ("success", "image", "model", "prompt", "aspect_ratio", "modality", "provider"):
            assert key in result
        assert result["modality"] == "image"
        assert result.get("source_image_count") == 2
        assert result.get("reference_image_count") == 1
        # Must not claim edit success / identity fidelity from HTTP success.
        for forbidden in ("identity_preserved", "edit_verified", "fidelity_ok"):
            assert forbidden not in result


# ---------------------------------------------------------------------------
# Backward compatibility
# ---------------------------------------------------------------------------


class TestBackwardCompatibility:
    def test_single_source_unchanged_semantics(self, provider, router, intercept):
        result = provider.generate("edit", image_url=str(POSTER))
        assert result.get("success") is True, result
        body = _body_json(intercept)
        assert "image_b64" in body
        assert not body.get("reference_b64_list"), "single source must not invent references"

        router_body, headers = router._pc_body("/v1/images/edits", body)
        assert headers["Content-Type"].startswith("multipart/form-data")
        files = _file_parts(router_body, headers["Content-Type"])
        assert [f["filename"] for f in files] == ["image.png"]
        assert base64.b64decode(body["image_b64"]) == files[0]["data"]

    def test_router_single_image_matches_legacy_multipart(self, router):
        legacy = {"model": "qwen-image-2.1", "prompt": "p", "n": 1, "image_b64": _b64_png(POSTER)}
        body, headers = router._pc_body("/v1/images/edits", legacy)
        files = _file_parts(body, headers["Content-Type"])
        assert [f["filename"] for f in files] == ["image.png"]
        assert files[0]["data"] == POSTER.read_bytes()
        # Field ordering/values preserved for the legacy single-image path.
        assert b'name="model"\r\n\r\nqwen-image-2.1' in body
        assert b'name="prompt"\r\n\r\np' in body
        assert b"mask" not in body

    def test_text_only_unchanged(self, provider, router, intercept):
        result = provider.generate("a cat", aspect_ratio="square")
        assert result.get("success") is True, result
        assert result["modality"] == "text"
        assert len(intercept.calls) == 1
        assert intercept.calls[0]["url"].endswith("/v1/images/generations")
        body = _body_json(intercept)
        assert "image_b64" not in body

        out_body, headers = router._pc_body("/v1/images/generations", body)
        assert headers["Content-Type"] == "application/json"
        assert json.loads(out_body) == body

    def test_unknown_kwargs_do_not_add_capabilities(self, provider, router, intercept):
        result = provider.generate(
            "edit",
            image_url=str(POSTER),
            mask_b64=base64.b64encode(b"mask").decode(),
            size="9999x9999",
            style="anime",
        )
        assert result.get("success") is True, result
        body = _body_json(intercept)
        assert "mask_b64" not in body, "no mask support is advertised, so none may be sent"
        assert "style" not in body
        router_body, headers = router._pc_body("/v1/images/edits", body)
        assert all(f["name"] != "mask" for f in _file_parts(router_body, headers["Content-Type"]))


# ---------------------------------------------------------------------------
# Rejection happens before any network I/O, never silently
# ---------------------------------------------------------------------------


class TestRejectionBeforeIo:
    def test_over_limit_rejected_before_io(self, provider, intercept):
        result = provider.generate(
            "edit",
            image_url=str(POSTER),
            reference_image_urls=[str(REFERENCE), str(POSTER), "/tmp/pc-local-third.png"],
        )
        assert result.get("success") is False
        assert result.get("error_type") == "invalid_argument"
        assert intercept.calls == [], "over-limit input must fail before any HTTP request"

    def test_ref_only_over_limit_rejected_before_io(self, provider, intercept):
        result = provider.generate(
            "edit",
            reference_image_urls=[str(POSTER), str(REFERENCE), "/tmp/pc-local-third.png"],
        )
        assert result.get("success") is False
        assert result.get("error_type") == "invalid_argument"
        assert intercept.calls == []

    def test_malformed_reference_rejected_before_io(self, provider, intercept):
        result = provider.generate(
            "edit", image_url=str(POSTER), reference_image_urls=[str(REFERENCE), 123]
        )
        assert result.get("success") is False
        assert result.get("error_type") == "invalid_argument"
        assert intercept.calls == []

    def test_non_list_references_rejected_before_io(self, provider, intercept):
        result = provider.generate("edit", image_url=str(POSTER), reference_image_urls={"bad": 1})
        assert result.get("success") is False
        assert result.get("error_type") == "invalid_argument"
        assert intercept.calls == []

    def test_missing_reference_fails_not_silently_dropped(self, provider, intercept):
        result = provider.generate(
            "edit", image_url=str(POSTER), reference_image_urls=["/tmp/pc-local-missing-ref.png"]
        )
        assert result.get("success") is False
        assert result.get("error_type") == "invalid_argument"
        assert result.get("modality") != "text"
        assert intercept.calls == []

    def test_missing_source_fails_not_text_fallback(self, provider, intercept):
        result = provider.generate("edit", image_url="/tmp/pc-local-missing-source.png")
        assert result.get("success") is False
        assert result.get("error_type") == "invalid_argument"
        assert result.get("modality") != "text"
        assert intercept.calls == []


# ---------------------------------------------------------------------------
# Blank / empty / corrupt source inputs (provider) — must fail, never silently
# skipped or forwarded as arbitrary bytes.
# ---------------------------------------------------------------------------


class TestBlankAndCorruptSources:
    def test_blank_image_url_rejected_before_io(self, provider, intercept):
        result = provider.generate("edit", image_url="   ")
        assert result.get("success") is False
        assert result.get("error_type") == "invalid_argument"
        assert intercept.calls == []

    def test_blank_reference_rejected_before_io(self, provider, intercept):
        result = provider.generate("edit", reference_image_urls=["  "])
        assert result.get("success") is False
        assert result.get("error_type") == "invalid_argument"
        assert intercept.calls == []

    def test_blank_reference_with_valid_base_rejected(self, provider, intercept):
        result = provider.generate("edit", image_url=str(POSTER), reference_image_urls=[""])
        assert result.get("success") is False
        assert result.get("error_type") == "invalid_argument"
        assert intercept.calls == []

    def test_blank_base_with_valid_reference_rejected(self, provider, intercept):
        result = provider.generate("edit", image_url=" ", reference_image_urls=[str(REFERENCE)])
        assert result.get("success") is False
        assert result.get("error_type") == "invalid_argument"
        assert intercept.calls == []

    def test_empty_data_url_base_rejected(self, provider, intercept):
        result = provider.generate("edit", image_url="data:image/png;base64,")
        assert result.get("success") is False
        assert result.get("error_type") == "invalid_argument"
        assert intercept.calls == []

    def test_empty_data_url_reference_rejected(self, provider, intercept):
        result = provider.generate(
            "edit", image_url=str(POSTER), reference_image_urls=["data:image/png;base64,"]
        )
        assert result.get("success") is False
        assert result.get("error_type") == "invalid_argument"
        assert intercept.calls == []

    def test_non_base64_data_url_rejected(self, provider, intercept):
        result = provider.generate("edit", image_url="data:image/png;base64,@@not-b64@@")
        assert result.get("success") is False
        assert result.get("error_type") == "invalid_argument"
        assert intercept.calls == []

    def test_zero_byte_file_rejected(self, provider, intercept, tmp_path):
        empty = tmp_path / "empty.png"
        empty.write_bytes(b"")
        result = provider.generate("edit", image_url=str(empty))
        assert result.get("success") is False
        assert result.get("error_type") == "invalid_argument"
        assert intercept.calls == []

    def test_corrupt_image_bytes_rejected(self, provider, intercept, tmp_path):
        corrupt = tmp_path / "corrupt.png"
        corrupt.write_bytes(b"this is definitely not a png")
        result = provider.generate("edit", image_url=str(corrupt))
        assert result.get("success") is False
        assert result.get("error_type") == "invalid_argument"
        assert intercept.calls == []

    def test_corrupt_reference_rejected_with_valid_base(self, provider, intercept, tmp_path):
        corrupt = tmp_path / "corrupt-ref.png"
        corrupt.write_bytes(b"nope")
        result = provider.generate(
            "edit", image_url=str(POSTER), reference_image_urls=[str(corrupt)]
        )
        assert result.get("success") is False
        assert result.get("error_type") == "invalid_argument"
        assert intercept.calls == []


class TestTextOnlyAndLegacyCompat:
    def test_omitted_source_is_text_only(self, provider, intercept):
        result = provider.generate("a cat")
        assert result.get("success") is True
        assert result["modality"] == "text"
        assert len(intercept.calls) == 1
        assert intercept.calls[0]["url"].endswith("/v1/images/generations")

    def test_empty_reference_list_is_text_only(self, provider, intercept):
        result = provider.generate("a cat", reference_image_urls=[])
        assert result.get("success") is True
        assert result["modality"] == "text"
        assert intercept.calls[0]["url"].endswith("/v1/images/generations")

    def test_legacy_extra_kwargs_not_rejected(self, provider, intercept):
        result = provider.generate(
            "edit",
            image_url=str(POSTER),
            model="qwen-image-2.1",
            upscale=True,
            seed=7,
            num_inference_steps=30,
            guidance_scale=3.0,
        )
        assert result.get("success") is True, result
        assert result["modality"] == "image"


# ---------------------------------------------------------------------------
# Router: malformed edit payload -> structured HTTP 400 BEFORE probe/wake
# ---------------------------------------------------------------------------


class _FakeEditHandler:
    """Minimal stand-in for the router Handler so do_POST can be driven offline."""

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

    def _probe(*args, **kwargs):
        calls["probe"] += 1
        return "ready"

    def _ensure(*args, **kwargs):
        calls["ensure"] += 1
        return "ready"

    monkeypatch.setattr(router, "probe_pc", _probe)
    monkeypatch.setattr(router, "ensure_pc", _ensure)
    monkeypatch.setattr(router.http.client, "HTTPConnection", _FakePCConnection)
    return calls


class TestRouterEditPayloadValidation:
    def _post(self, router, payload):
        body = json.dumps({"model": "qwen-image-2.1", **payload}).encode()
        handler = _FakeEditHandler("/v1/images/edits", body)
        handler._forward = types.MethodType(router.Handler._forward, handler)
        router.Handler.do_POST(handler)
        return handler

    def test_validator_accepts_valid_and_rejects_malformed(self, router):
        validator = router._pc_edit_payload_error
        valid = _b64_png(POSTER)
        ref = _b64_png(REFERENCE)
        assert validator("/v1/images/edits", {"image_b64": valid}) is None
        assert validator("/v1/images/edits", {"image_b64": valid, "reference_b64_list": [ref]}) is None
        assert validator("/v1/images/generations", {"prompt": "x"}) is None
        bad = [
            {"image_b64": ""},
            {"image_b64": "!!!bad!!!"},
            {"image_b64": valid, "reference_b64_list": [123]},
            {"image_b64": valid, "reference_b64_list": [None]},
            {"image_b64": valid, "reference_b64_list": [""]},
            {"image_b64": valid, "reference_b64_list": "YQ=="},
            {"image_b64": valid, "reference_b64_list": {"a": 1}},
            {"image_b64": valid, "reference_b64_list": ["!!!bad!!!"]},
        ]
        for payload in bad:
            assert validator("/v1/images/edits", payload) is not None, payload

    def test_malformed_edit_payload_gets_http400_before_pc(self, router, pc_guard):
        valid = _b64_png(POSTER)
        ref = _b64_png(REFERENCE)
        bad = [
            {"image_b64": valid, "reference_b64_list": [123]},
            {"image_b64": valid, "reference_b64_list": [None]},
            {"image_b64": valid, "reference_b64_list": [""]},
            {"image_b64": valid, "reference_b64_list": "YQ=="},
            {"image_b64": valid, "reference_b64_list": {"a": 1}},
            {"image_b64": valid, "reference_b64_list": ["!!!bad!!!"]},
            {"image_b64": "", "reference_b64_list": [ref]},
            {"image_b64": "!!!bad!!!"},
        ]
        for payload in bad:
            handler = self._post(router, payload)
            assert handler.responses, f"no structured response for {payload}"
            assert handler.responses[-1]["code"] == 400, (payload, handler.responses)
        assert pc_guard["probe"] == 0, "validation must run before probe_pc"
        assert pc_guard["ensure"] == 0, "validation must run before ensure_pc"

    def test_valid_edit_payload_is_not_rejected(self, router, pc_guard):
        handler = self._post(
            router,
            {"image_b64": _b64_png(POSTER), "reference_b64_list": [_b64_png(REFERENCE)]},
        )
        assert all(r["code"] != 400 for r in handler.responses), handler.responses
