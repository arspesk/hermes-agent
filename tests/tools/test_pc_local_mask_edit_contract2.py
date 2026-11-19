"""Second-round regression tests for the staged Qwen masked-edit expansion.

Targets the final review's blockers:
  Blocker 1 — mask dimension contract (validate vs SOURCE base, resample to the
              emitted base; non-/32 and over-emit-cap sources must now mask).
  Blocker 2 — post-conversion (band-aware) byte budget for palette/1-bit/L/F.
  Blocker 3 — a nonzero outside-mask preservation count must fail the edit.

All transports are mocked (``urllib.request.urlopen`` replaced); NO live request
is ever issued. Fail-first is proven by running this file against the immutable
``v1`` snapshot via PC_LOCAL_PLUGIN_PATH / PC_AI_ROUTER_PATH / PC_IMAGE_TOOL_PATH.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.machinery
import importlib.util
import io
import json
import os
import sys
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

# ci-env: these load the DEPLOYED user plugin / router from ~/.hermes, which a CI checkout does not have.
# Skip cleanly when they are absent; on the live tree they run in full.
pytestmark.append(pytest.mark.skipif(
    not PLUGIN_PATH.exists(),
    reason=f"deployed pc-local assets not present ({PLUGIN_PATH}); set PC_LOCAL_PLUGIN_PATH / PC_AI_ROUTER_PATH",
))
# Default to the checkout this test file lives in (in a live install that is
# ~/.hermes/hermes-agent, as before); never a different tree than the one under test.
REPO_ROOT = Path(os.environ.get("PC_REPO_ROOT") or Path(__file__).resolve().parents[2])
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_CACHE: dict[str, Any] = {}


def _uniq(prefix: str, path: Path) -> str:
    return f"{prefix}_{hashlib.sha1(str(path).encode()).hexdigest()[:10]}"


def _load(path: Path, prefix: str):
    key = f"{prefix}:{path}"
    if key not in _CACHE:
        name = _uniq(prefix, path)
        loader = importlib.machinery.SourceFileLoader(name, str(path))
        spec = importlib.util.spec_from_loader(name, loader)
        module = importlib.util.module_from_spec(spec)
        loader.exec_module(module)
        _CACHE[key] = module
    return _CACHE[key]


@pytest.fixture
def plugin():
    return _load(PLUGIN_PATH, "pc_fix2_plugin")


@pytest.fixture
def provider(plugin):
    return plugin.PCLocalImageGenProvider()


# ---------------------------------------------------------------------------
# Fixtures / transport
# ---------------------------------------------------------------------------


def _png_bytes(color=(0, 255, 0), size=(64, 64), mode="RGB") -> bytes:
    from PIL import Image

    im = Image.new(mode, size, color)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def _write_png(path: Path, color, size=(64, 64), mode="RGB") -> Path:
    path.write_bytes(_png_bytes(color, size, mode))
    return path


def _mask_png_bytes(size, box) -> bytes:
    from PIL import Image

    im = Image.new("L", size, 0)
    for x in range(box[0], box[2]):
        for y in range(box[1], box[3]):
            im.putpixel((x, y), 255)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


class _FakeResponse:
    def __init__(self, payload):
        self._body = json.dumps(payload).encode()

    def read(self, *_a, **_k):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


class _Capture:
    """Captures urlopen calls; returns a canned REAL-PNG payload. No live network."""

    def __init__(self, payload=None, candidates=None):
        self.calls: list[dict[str, Any]] = []
        # candidates: optional dict keyed by request body substring -> image bytes,
        # so a test can make the backend candidate match a specific emitted size.
        self.payload = payload
        self.candidates = candidates or {}

    def _pick(self, body: bytes):
        for needle, img in self.candidates.items():
            if needle.encode() in body:
                return img
        return _png_bytes((0, 255, 0), (64, 64))

    def __call__(self, request, timeout=None, **_kwargs):
        body = getattr(request, "data", b"") or b""
        self.calls.append({"url": getattr(request, "full_url", str(request)), "data": body})
        if self.payload is not None:
            return _FakeResponse(self.payload)
        img = self._pick(body)
        return _FakeResponse({"data": [{"b64_json": base64.b64encode(img).decode()}]})


@pytest.fixture
def intercept(monkeypatch):
    cap = _Capture()
    monkeypatch.setattr(urllib.request, "urlopen", cap)
    return cap


def _body_json(cap: _Capture, index: int = 0) -> dict[str, Any]:
    return json.loads(cap.calls[index]["data"].decode())


# ---------------------------------------------------------------------------
# Blocker 1 — mask size contract vs SOURCE base
# ---------------------------------------------------------------------------


class TestBlocker1MaskSizeContract:
    def _run(self, provider, intercept, tmp_path, source_size, mask_size, mask_box):
        base = _write_png(tmp_path / "base.png", (255, 0, 0), size=source_size)
        mask = tmp_path / "mask.png"
        mask.write_bytes(_mask_png_bytes(mask_size, mask_box))
        # Make the backend candidate match whatever the emitted base will be by
        # returning a same-size-as-emitted PNG (composite requires an exact match).
        # We compute it from the emitted `size` in the request body.
        for call in []:
            pass
        return provider.generate("edit", image_url=str(base), mask_image_url=str(mask))

    def test_non_multiple_of_32_source_masks_with_source_size(self, provider, monkeypatch, tmp_path):
        # 500x500 -> emitted 480x480; mask authored at the SOURCE size must work.
        base = _write_png(tmp_path / "base.png", (255, 0, 0), size=(500, 500))
        mask = tmp_path / "mask.png"
        mask.write_bytes(_mask_png_bytes((500, 500), (100, 100, 400, 400)))

        cap = _Capture(candidates={"500": _png_bytes((0, 255, 0), (480, 480))})

        def _urlopen(request, timeout=None, **_k):
            body = getattr(request, "data", b"") or b""
            cap.calls.append({"url": getattr(request, "full_url", str(request)), "data": body})
            # candidate must match the emitted size encoded in the body ("480x480")
            import re as _re
            m = _re.search(rb'"size": "(\d+)x(\d+)"', body)
            size = (int(m.group(1)), int(m.group(2))) if m else (480, 480)
            img = _png_bytes((0, 255, 0), size)
            return _FakeResponse({"data": [{"b64_json": base64.b64encode(img).decode()}]})

        monkeypatch.setattr(urllib.request, "urlopen", _urlopen)
        out = provider.generate("edit", image_url=str(base), mask_image_url=str(mask))
        assert out["success"] is True, out
        assert out["mask_mode"] == "post_composite"
        assert out["mask_outside_pixel_diff_count"] == 0

    def test_over_emit_cap_source_masks_with_source_size(self, provider, monkeypatch, tmp_path):
        # 1536x1024 -> emitted 1280x832; mask at SOURCE size must work.
        base = _write_png(tmp_path / "base.png", (200, 50, 50), size=(1536, 1024))
        mask = tmp_path / "mask.png"
        mask.write_bytes(_mask_png_bytes((1536, 1024), (200, 200, 1300, 800)))

        def _urlopen(request, timeout=None, **_k):
            import re as _re
            body = getattr(request, "data", b"") or b""
            m = _re.search(rb'"size": "(\d+)x(\d+)"', body)
            size = (int(m.group(1)), int(m.group(2))) if m else (1280, 832)
            img = _png_bytes((0, 200, 0), size)
            return _FakeResponse({"data": [{"b64_json": base64.b64encode(img).decode()}]})

        monkeypatch.setattr(urllib.request, "urlopen", _urlopen)
        out = provider.generate("edit", image_url=str(base), mask_image_url=str(mask))
        assert out["success"] is True, out
        assert out["mask_outside_pixel_diff_count"] == 0

    def test_mask_matching_source_still_succeeds(self, provider, monkeypatch, tmp_path):
        base = _write_png(tmp_path / "base.png", (255, 0, 0), size=(384, 384))
        mask = tmp_path / "mask.png"
        mask.write_bytes(_mask_png_bytes((384, 384), (64, 64, 320, 320)))
        monkeypatch.setattr(urllib.request, "urlopen",
                            _Capture(payload={"data": [{"b64_json": base64.b64encode(_png_bytes((0, 255, 0), (384, 384))).decode()}]}))
        out = provider.generate("edit", image_url=str(base), mask_image_url=str(mask))
        assert out["success"] is True, out

    def test_true_mismatch_still_rejected(self, provider, intercept, tmp_path):
        # Mask is neither the source size nor the emitted size -> reject.
        base = _write_png(tmp_path / "base.png", (255, 0, 0), size=(500, 500))
        mask = tmp_path / "mask.png"
        mask.write_bytes(_mask_png_bytes((333, 333), (50, 50, 280, 280)))
        out = provider.generate("edit", image_url=str(base), mask_image_url=str(mask))
        assert out["success"] is False
        assert out["error_type"] == "invalid_argument"
        assert intercept.calls == []


# ---------------------------------------------------------------------------
# Blocker 2 — band-aware (post-conversion) budget
# ---------------------------------------------------------------------------


class TestBlocker2BandAwareBudget:
    def test_palette_source_under_bytes_budget_rejected_before_alloc(self, plugin):
        # Header-only check: declared mode "P" but post-conversion is RGBA (4x).
        # 8000x4000 P -> 128 MB RGBA > 96 MiB budget. Must be rejected at header.
        from PIL import Image

        im = Image.new("P", (8000, 4000))  # palette, tiny to build
        buf = io.BytesIO(); im.save(buf, "PNG")
        with pytest.raises(ValueError):
            plugin._open_bounded(buf.getvalue(), max_bytes=plugin._MAX_SOURCE_RAW_BYTES,
                                 max_pixels=plugin._MAX_SOURCE_PIXELS, label="source image")

    def test_one_bit_source_under_budget_rejected(self, plugin):
        from PIL import Image

        im = Image.new("1", (9000, 9000))  # 81M px; > 64M pixel cap
        buf = io.BytesIO(); im.save(buf, "PNG")
        with pytest.raises(ValueError):
            plugin._open_bounded(buf.getvalue(), max_bytes=plugin._MAX_SOURCE_RAW_BYTES,
                                 max_pixels=plugin._MAX_SOURCE_PIXELS, label="source image")

    def test_palette_small_source_passes_and_is_rgba(self, plugin):
        from PIL import Image

        im = Image.new("P", (8, 8))
        buf = io.BytesIO(); im.save(buf, "PNG")
        out = plugin._open_bounded(buf.getvalue(), max_bytes=plugin._MAX_SOURCE_RAW_BYTES,
                                   max_pixels=plugin._MAX_SOURCE_PIXELS, label="source image")
        assert plugin._raw_bytes(out) == 8 * 8 * 4  # RGBA, counted post-conversion

    def test_target_channels_is_post_conversion(self, plugin):
        assert plugin._target_channels("P") == 4
        assert plugin._target_channels("L") == 3
        assert plugin._target_channels("1") == 3
        assert plugin._target_channels("RGB") == 3
        assert plugin._target_channels("RGBA") == 4

    def test_pixel_cap_is_pixels_not_bytes(self, plugin):
        # A very wide, very short image must be rejected by the PIXEL cap, not
        # accepted because its byte count is small.
        from PIL import Image

        im = Image.new("1", (20000, 20000))  # 400M px
        buf = io.BytesIO(); im.save(buf, "PNG")
        with pytest.raises(ValueError):
            plugin._open_bounded(buf.getvalue(), max_bytes=10 ** 12,
                                 max_pixels=plugin._MAX_SOURCE_PIXELS, label="x")


# ---------------------------------------------------------------------------
# Blocker 3 — nonzero outside-mask diff fails
# ---------------------------------------------------------------------------


class TestBlocker3PreservationFailure:
    def test_nonzero_outside_diff_fails(self, provider, plugin, monkeypatch, tmp_path):
        base = _write_png(tmp_path / "base.png", (255, 0, 0), size=(64, 64))
        mask = tmp_path / "mask.png"
        mask.write_bytes(_mask_png_bytes((64, 64), (16, 16, 48, 48)))
        monkeypatch.setattr(urllib.request, "urlopen",
                            _Capture(payload={"data": [{"b64_json": base64.b64encode(_png_bytes((0, 255, 0), (64, 64))).decode()}]}))
        # Force the preservation checker to report a broken composite.
        monkeypatch.setattr(plugin, "_outside_mask_diff_count", lambda *a, **k: 7)
        out = provider.generate("edit", image_url=str(base), mask_image_url=str(mask))
        assert out["success"] is False
        assert out["error_type"] == "mask_preservation_error"

    def test_zero_diff_still_succeeds(self, provider, monkeypatch, tmp_path):
        base = _write_png(tmp_path / "base.png", (255, 0, 0), size=(64, 64))
        mask = tmp_path / "mask.png"
        mask.write_bytes(_mask_png_bytes((64, 64), (16, 16, 48, 48)))
        monkeypatch.setattr(urllib.request, "urlopen",
                            _Capture(payload={"data": [{"b64_json": base64.b64encode(_png_bytes((0, 255, 0), (64, 64))).decode()}]}))
        out = provider.generate("edit", image_url=str(base), mask_image_url=str(mask))
        assert out["success"] is True, out
        assert out.get("mask_outside_pixel_diff_count") == 0


# ---------------------------------------------------------------------------
# Non-blocking — single decode on the unmasked/plain path
# ---------------------------------------------------------------------------


class TestSingleDecode:
    def test_unmasked_path_decodes_each_source_once(self, provider, plugin, tmp_path, monkeypatch):
        base = _write_png(tmp_path / "base.png", (255, 0, 0), size=(1536, 1024))
        calls = {"open_bounded": 0, "encode": 0}
        real_open = plugin._open_bounded
        real_encode = plugin._encode_png_and_size

        def _open(data, **kw):
            calls["open_bounded"] += 1
            return real_open(data, **kw)

        def _encode(im):
            calls["encode"] += 1
            return real_encode(im)

        monkeypatch.setattr(plugin, "_open_bounded", _open)
        monkeypatch.setattr(plugin, "_encode_png_and_size", _encode)
        monkeypatch.setattr(urllib.request, "urlopen",
                            _Capture(payload={"data": [{"b64_json": base64.b64encode(_png_bytes((0, 255, 0), (1280, 832))).decode()}]}))
        # ensure emitted size matches the canned candidate
        out = provider.generate("edit", image_url=str(base))
        assert out["success"] is True, out
        # one source -> exactly one decode of the source bytes + one encode.
        assert calls["open_bounded"] == 1, calls
        assert calls["encode"] == 1, calls
