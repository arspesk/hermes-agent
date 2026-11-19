"""Contract tests for ``~/.hermes/scripts/text_field_edit.py``.

The script replaces text fields on a rendered card deterministically: it
removes the old glyphs against a local background estimate (never a flat
fill), renders the new text in a font matched to a style-source line, and
guarantees every pixel outside the edited boxes is byte-identical.

The panel built here mirrors the real ID-card fixture: a flat yellow band
holding the style line ("JOSIE BRUIN") above a diagonal gradient band holding
the fields being edited, all drawn with a real system font. The clean
background is known analytically, so glyph removal can be checked against
ground truth instead of against the script's own estimate.

``TEXT_FIELD_EDIT_PATH`` overrides the script location.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

# ci-env: numpy and Pillow are not part of the CI test dependencies; skip the module when either is missing.
np = pytest.importorskip("numpy")
PIL_Image = pytest.importorskip("PIL.Image")
from PIL import Image, ImageDraw, ImageFont

SCRIPT = Path(
    os.environ.get("TEXT_FIELD_EDIT_PATH")
    or (Path.home() / ".hermes" / "scripts" / "text_field_edit.py")
)

pytestmark = pytest.mark.skipif(
    not SCRIPT.is_file(), reason=f"text_field_edit.py not installed at {SCRIPT}"
)

_FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)

W, H = 720, 300
SPLIT_Y = 110  # rows above are flat, rows below carry the gradient
TEXT_X = 40
SIZE = 40
INK = (24, 24, 28)
PAD = 10

NAME = ("JOSIE BRUIN", 30)
NUMBER = ("9999999999", 140)
ROLE = ("STAFF ASSISTANT", 215)

INK_DIFF = 100  # |pixel - clean background| above this is unambiguously glyph core
INK = 24  # luminance of the glyph ink itself, for masking rendered output


def _font_path() -> str:
    for candidate in _FONT_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    pytest.skip("no system TrueType font available")


def _background() -> np.ndarray:
    y, x = np.mgrid[0:H, 0:W].astype(float)
    bg = np.empty((H, W, 3), float)
    bg[:] = (236, 204, 52)
    # Diagonal ramp + vertical shading: a flat fill here is visibly wrong.
    t = (x / (W - 1)) * 0.7 + ((y - SPLIT_Y) / (H - SPLIT_Y)) * 0.3
    lo, hi = np.array([188, 150, 24.0]), np.array([252, 232, 116.0])
    ramp = lo + (hi - lo) * t[..., None]
    lower = y >= SPLIT_Y
    bg[lower] = ramp[lower]
    return bg.round().astype(np.uint8)


def _box_for(draw: ImageDraw.ImageDraw, font, text: str, y: int) -> list:
    x0, y0, x1, y1 = draw.textbbox((TEXT_X, y), text, font=font)
    return [x0 - PAD, y0 - PAD, x1 + PAD, y1 + PAD]


@pytest.fixture
def panel(tmp_path):
    font_path = _font_path()
    font = ImageFont.truetype(font_path, SIZE)
    bg = _background()
    img = Image.fromarray(bg.copy())
    draw = ImageDraw.Draw(img)
    boxes = {}
    for key, (text, y) in {"name": NAME, "number": NUMBER, "role": ROLE}.items():
        draw.text((TEXT_X, y), text, font=font, fill=INK)
        boxes[key] = _box_for(draw, font, text, y)
    src = tmp_path / "panel.png"
    img.save(src)
    return {
        "src": src,
        "bg": bg,
        "orig": np.asarray(Image.open(src).convert("RGB")).copy(),
        "boxes": boxes,
        "font": font,
        "font_path": font_path,
        "tmp": tmp_path,
    }


def _run(*args, timeout: int = 180) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, args)],
        capture_output=True, text=True, timeout=timeout, check=False,
    )


def _diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(a.astype(int) - b.astype(int)).max(axis=-1)


def _region(mask: np.ndarray, box) -> np.ndarray:
    x0, y0, x1, y1 = box
    out = np.zeros_like(mask, dtype=bool)
    out[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
    return out


def _box_mask(box) -> np.ndarray:
    return _region(np.ones((H, W), bool), box)


def _ink_rows(mask: np.ndarray) -> int:
    rows = np.flatnonzero(mask.any(axis=1))
    return int(rows[-1] - rows[0] + 1) if rows.size else 0


def _dilate(mask: np.ndarray, r: int) -> np.ndarray:
    out = mask.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
    return out


def _ink_runs(gray: np.ndarray, box, thr: int = 110) -> list:
    """Column runs of ink inside ``box``: ``[(x0, x1), ...]``, >=2px wide."""
    x0, y0, x1, y1 = box
    col = (gray[y0:y1, x0:x1] < thr).any(axis=0)
    runs, start = [], None
    for i, present in enumerate(col):
        if present and start is None:
            start = i
        elif not present and start is not None:
            runs.append((start + x0, i + x0))
            start = None
    if start is not None:
        runs.append((start + x0, x1))
    return [r for r in runs if r[1] - r[0] >= 2]


def _draw_tracked(draw, xy, text, font, fill, spacing: float):
    """Draw ``text`` one glyph at a time with extra advance between glyphs."""
    x, y = xy
    for ch in text:
        draw.text((x, y), ch, font=font, fill=fill)
        x += font.getlength(ch) + spacing
    return x


def _mask_metrics(orig: np.ndarray, bg: np.ndarray, box) -> dict:
    """Cap height / median gap / min gap / ink width of text drawn on ``bg``.

    Measured from the image itself against the known background, so the test
    never asks the script what it thinks it should have measured.
    """
    ink = _region(_diff(orig, bg) > INK_DIFF, box)
    ys, xs = np.nonzero(ink)
    assert ys.size, f"fixture precondition: no ink in {box}"
    runs = _ink_runs(orig.mean(axis=2), box, thr=int(INK))
    gaps = [runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1)]
    return {
        "cap_height": int(ys.max() - ys.min() + 1),
        "runs": len(runs),
        "gaps": gaps,
        "median_gap": float(np.median(gaps)) if gaps else 0.0,
        "min_gap": int(min(gaps)) if gaps else 0,
        "ink_width": int(xs.max() - xs.min() + 1),
    }


def _edit(panel, fields, **extra):
    out = panel["tmp"] / "out.png"
    report = panel["tmp"] / "report.json"
    args = ["--image", panel["src"], "--out", out, "--report", report]
    for field in fields:
        args += ["--field", json.dumps(field)]
    for key, value in extra.items():
        args += [f"--{key.replace('_', '-')}", value]
    proc = _run(*args)
    return proc, out, report


@pytest.fixture
def edited(panel):
    boxes = panel["boxes"]
    fields = [
        {"box": boxes["number"], "text": "7382941056", "style_from": boxes["name"]},
        {"box": boxes["role"], "text": "STUDENT", "style_from": boxes["name"]},
    ]
    proc, out, report = _edit(panel, fields)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    return {
        **panel,
        "out": np.asarray(Image.open(out).convert("RGB")),
        "report": json.loads(report.read_text()),
        "edit_boxes": [boxes["number"], boxes["role"]],
    }


def test_pixels_outside_every_box_are_byte_identical(edited):
    inside = np.zeros((H, W), bool)
    for box in edited["edit_boxes"]:
        inside |= _box_mask(box)
    assert edited["out"].shape == edited["orig"].shape
    assert np.array_equal(edited["out"][~inside], edited["orig"][~inside])
    # The style-source line itself was never touched.
    name = _box_mask(edited["boxes"]["name"])
    assert np.array_equal(edited["out"][name], edited["orig"][name])


def test_report_outside_changed_is_zero(edited):
    report = edited["report"]
    assert report["ok"] is True
    assert report["outside_changed"] == 0
    assert len(report["fields"]) == 2
    for field in report["fields"]:
        assert field["ok"] is True
        assert field["outside_changed"] == 0
        assert field["pixels_changed_inside"] > 0
        assert Path(field["font"]["path"]).is_file()
        assert isinstance(field["size"], int) and field["size"] > 0
        assert "letter_spacing" in field
        assert field["font"]["score"] is not None
        assert field["font"]["candidates_evaluated"], "font scoring must report its candidates"


def test_old_ink_is_gone(edited):
    """'STAFF ASSISTANT' -> 'STUDENT': the old tail past the new text must be clean panel."""
    bg, orig, out = edited["bg"], edited["orig"], edited["out"]
    box = edited["boxes"]["role"]
    tail_x0 = TEXT_X + int(edited["font"].getlength("STUDENT") * 1.3)
    tail = [tail_x0, box[1], box[2], box[3]]

    old_ink = _region(_diff(orig, bg) > INK_DIFF, tail)
    assert old_ink.sum() > 500, "fixture precondition: old glyphs must exist in the tail"

    residual = _diff(out, bg)[_box_mask(tail)]
    assert residual.max() <= 48, f"old glyph remnant: max residual {residual.max()}"
    assert np.percentile(residual, 99) <= 20


def test_new_text_bbox_is_inside_its_box(edited):
    bg, out = edited["bg"], edited["out"]
    for field, box in zip(edited["report"]["fields"], edited["edit_boxes"]):
        rx0, ry0, rx1, ry1 = field["rendered_bbox"]
        x0, y0, x1, y1 = box
        assert x0 <= rx0 < rx1 <= x1 and y0 <= ry0 < ry1 <= y1, (field["rendered_bbox"], box)
        # The reported bbox agrees with the ink actually in the output.
        ink = _region(_diff(out, bg) > INK_DIFF, box)
        ys, xs = np.nonzero(ink)
        assert ys.size, "no new ink rendered"
        assert rx0 - 3 <= xs.min() and xs.max() < rx1 + 3
        assert ry0 - 3 <= ys.min() and ys.max() < ry1 + 3


def test_cap_height_matches_style_line(edited):
    bg, orig, out = edited["bg"], edited["orig"], edited["out"]
    source_cap = _ink_rows(_region(_diff(orig, bg) > INK_DIFF, edited["boxes"]["name"]))
    assert source_cap > 20

    for field, box in zip(edited["report"]["fields"], edited["edit_boxes"]):
        new_cap = _ink_rows(_region(_diff(out, bg) > INK_DIFF, box))
        measured = field["measured"]["cap_height"]
        assert abs(measured - source_cap) <= 0.10 * source_cap, (measured, source_cap)
        assert field["measured"]["stroke_width"] > 0
        if abs(new_cap - source_cap) <= 0.10 * source_cap:
            continue
        # A replacement that is naturally wider than its box is shrunk to fit
        # rather than tightened into fused glyphs (the tracking bug). Shrinking
        # may only ever reduce the cap, and the render must still sit in its box.
        assert new_cap < source_cap, (field["text"], new_cap, source_cap)
        rx0, ry0, rx1, ry1 = field["rendered_bbox"]
        assert box[0] <= rx0 and rx1 <= box[2] and box[1] <= ry0 and ry1 <= box[3]


# ---------------------------------------------------------------------------
# Tracking regression: digits must never fuse to hit a width target
# ---------------------------------------------------------------------------


def test_digits_render_one_run_per_glyph(edited):
    """The shipped bug fused ~7 digits into one 129px blob at spacing -6.778."""
    gray = edited["out"].astype(int).mean(axis=2).astype(np.uint8)
    box = edited["boxes"]["number"]
    text = edited["report"]["fields"][0]["text"]
    runs = _ink_runs(gray, box)
    assert len(runs) == len(text), (len(runs), [r[1] - r[0] for r in runs])
    gaps = [runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1)]
    assert min(gaps) >= 3, gaps


def test_letter_spacing_never_negative_for_wide_style(tmp_path):
    """A box holding a narrow string replaced by a same-length wide one.

    This is the squeeze case: fitting the rendered total width to the field's
    own ``text_width`` forces a large negative tracking. Tracking must be
    floored at zero and the font shrunk instead.
    """
    font_path = _font_path()
    font = ImageFont.truetype(font_path, SIZE)
    bg = _background()
    img = Image.fromarray(bg.copy())
    draw = ImageDraw.Draw(img)
    draw.text((TEXT_X, 30), "JOSIE BRUIN", font=font, fill=INK)
    style = _box_for(draw, font, "JOSIE BRUIN", 30)
    draw.text((TEXT_X, 140), "IIIIIIIIII", font=font, fill=INK)
    box = _box_for(draw, font, "IIIIIIIIII", 140)
    src = tmp_path / "squeeze.png"
    img.save(src)

    proc, _out, report = _edit(
        {"src": src, "tmp": tmp_path},
        [{"box": box, "text": "MMMMMMMMMM", "style_from": style}],
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    field = json.loads(report.read_text())["fields"][0]
    assert field["letter_spacing"] >= 0.0, field["letter_spacing"]


def test_ringing_fringe_is_vacated(tmp_path):
    """A pale JPEG-ringing band around the old glyphs must be replaced too.

    Removing only the dark ink leaves the pale fringe the model painted around
    it, so the vacated band reads lighter than the surrounding background.
    Dilating the removal mask by 1-2 px vacates the fringe; the band's mean
    luminance must then be within 6 levels of the surrounding background.
    """
    font_path = _font_path()
    font = ImageFont.truetype(font_path, 44)
    bg = _background()
    img = Image.fromarray(bg.copy())
    draw = ImageDraw.Draw(img)
    draw.text((TEXT_X, 30), "JOSIE BRUIN", font=font, fill=INK)
    style = _box_for(draw, font, "JOSIE BRUIN", 30)
    draw.text((TEXT_X, 140), "9999999999", font=font, fill=INK)
    box = _box_for(draw, font, "9999999999", 140)

    arr = np.asarray(img).astype(int)
    ink = np.abs(arr - bg).max(axis=2) > INK_DIFF
    fringe = _dilate(ink, 2) & ~ink
    arr[fringe] = np.clip(bg[fringe] + 30, 0, 255)
    img = Image.fromarray(arr.astype(np.uint8))
    src = tmp_path / "fringe.png"
    img.save(src)

    proc, out, _report = _edit(
        {"src": src, "tmp": tmp_path},
        [{"box": box, "text": "7382941056", "style_from": style}],
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"

    o = np.asarray(Image.open(out).convert("RGB")).astype(int)
    new_ink = np.abs(o - bg).max(axis=2) > INK_DIFF
    vacated = fringe & ~_dilate(new_ink, 3)
    assert vacated.sum() > 100, "fixture precondition: fringe band"
    boxm = _box_mask(box)
    surround = boxm & ~_dilate(fringe | new_ink, 2)
    assert surround.sum() > 100, "fixture precondition: surrounding background"
    band = o.mean(axis=2)[vacated].mean()
    surr = o.mean(axis=2)[surround].mean()
    assert band - surr <= 6.0, (band, surr)



def test_panel_inside_box_is_not_scarred(edited):
    """No rectangle edge at the box border, and non-text pixels keep their shading."""
    bg, orig, out = edited["bg"], edited["orig"], edited["out"]
    old_ink_near = _dilate(_diff(orig, bg) > 8, 3)
    for field, box in zip(edited["report"]["fields"], edited["edit_boxes"]):
        rx0, ry0, rx1, ry1 = field["rendered_bbox"]
        new_text_near = _box_mask([rx0 - 3, ry0 - 3, rx1 + 3, ry1 + 3])
        untouched = _box_mask(box) & ~old_ink_near & ~new_text_near
        assert untouched.sum() > 0
        drift = _diff(out, orig)[untouched]
        assert drift.max() <= 10, f"background inside box drifted by {drift.max()}"

        # The 2-px ring just inside the border must blend with the ring outside it.
        x0, y0, x1, y1 = box
        ring = _box_mask(box) & ~_box_mask([x0 + 2, y0 + 2, x1 - 2, y1 - 2])
        edge = _diff(out, orig)[ring]
        assert edge.max() <= 8 and edge.mean() <= 2, (edge.max(), edge.mean())


# ---------------------------------------------------------------------------
# Gradient-band regression: glyph removal must not leave a halo
# ---------------------------------------------------------------------------

GRAD_TOP, GRAD_BOT = 40, 260
GRAD_LO = np.array([110, 108, 103.0])
GRAD_HI = np.array([250, 244, 224.0])


def _gradient_background() -> np.ndarray:
    """A smooth vertical gradient band (all background > 110), full panel size."""
    y = np.arange(H).astype(float)
    t = np.clip((y - GRAD_TOP) / (GRAD_BOT - GRAD_TOP), 0.0, 1.0)[:, None]
    ramp = GRAD_LO + (GRAD_HI - GRAD_LO) * t
    return np.repeat(ramp[:, None, :], W, axis=1).round().astype(np.uint8)


def test_gradient_band_background_has_no_halo(tmp_path):
    """The vacated glyph area must be rebuilt on the gradient, not flattened.

    A flat/plateau estimate cannot follow a ramp that changes appreciably across
    the box, so the reconstructed background drifts from the true panel. This
    pins the rebuilt background (where the old glyphs were) to the ramp.
    """
    font_path = _font_path()
    font = ImageFont.truetype(font_path, 44)
    bg = _gradient_background()
    img = Image.fromarray(bg.copy())
    draw = ImageDraw.Draw(img)
    text = "4829137065"
    y = 110
    draw.text((44, y), text, font=font, fill=(26, 26, 30))
    src = tmp_path / "gradient.png"
    img.save(src)

    tx0, ty0, tx1, ty1 = draw.textbbox((44, y), text, font=font)
    box = [tx0 - 12, ty0 - 12, tx1 + 12, ty1 + 12]

    out_path = tmp_path / "gradient_out.png"
    proc = _run(
        "--image", src, "--out", out_path,
        "--field", json.dumps({"box": box, "text": "9182736450"}),
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"

    orig = np.asarray(Image.open(src).convert("RGB")).astype(int)
    out = np.asarray(Image.open(out_path).convert("RGB")).astype(int)
    bg_int = bg.astype(int)

    # Where the old glyphs were, minus the newly rendered glyphs (and their
    # anti-aliasing fringe): the panel there must match the true gradient.
    old_ink = _diff(orig, bg_int) > INK_DIFF
    new_ink = out.mean(axis=2) < 110
    vacated = old_ink & ~new_ink & ~_dilate(new_ink, 3)
    assert vacated.sum() > 100, "fixture precondition: vacated glyph area"

    residual = _diff(out, bg_int)[vacated]
    assert residual.mean() <= 3.0, f"rebuilt background halo: mean {residual.mean():.2f}"
    assert np.percentile(residual, 95) <= 12, (
        f"rebuilt background halo p95 {np.percentile(residual, 95):.1f}"
    )

    outside = ~_box_mask(box)
    assert np.abs(out - orig).max(axis=2)[outside].max() == 0


# ---------------------------------------------------------------------------
# Metric reference: the field's OWN box outranks the style line
# ---------------------------------------------------------------------------


def test_field_reproduces_its_own_metrics_not_the_style_line(tmp_path):
    """A field set tighter/smaller than style_from must copy ITS OWN metrics.

    This is the shipped defect: the cap height and tracking were read from the
    style line (cap 35, median gap 6) and applied to a digit string set at
    cap 36 with a median gap of 4.5. The render overflowed, so the font was
    shrunk and the digits came back 28% shorter than the source's own.
    """
    font_path = _font_path()
    style_font = ImageFont.truetype(font_path, 30)
    field_font = ImageFont.truetype(font_path, 60)
    bg = _background()
    img = Image.fromarray(bg.copy())
    draw = ImageDraw.Draw(img)

    # Style line: small, and letterspaced well open.
    x = float(TEXT_X)
    for ch in "JOSIE":
        draw.text((x, 24), ch, font=style_font, fill=INK)
        x += style_font.getlength(ch)
    x += 12.0
    _draw_tracked(draw, (x, 24), "BRUIN", style_font, INK, 12.0)
    x += sum(style_font.getlength(ch) + 12.0 for ch in "BRUIN")
    sb = draw.textbbox((TEXT_X, 24), "JOSIE", font=style_font)
    style_box = [sb[0] - PAD, sb[1] - PAD, int(x) - PAD, sb[3] + PAD]

    # Field: large, and set at the font's own tight tracking.
    number = "1234567890"
    draw.text((TEXT_X, 150), number, font=field_font, fill=INK)
    box = _box_for(draw, field_font, number, 150)
    src = tmp_path / "tight_field.png"
    img.save(src)
    orig = np.asarray(Image.open(src).convert("RGB"))

    proc, out, report = _edit(
        {"src": src, "tmp": tmp_path},
        [{"box": box, "text": "9182736450", "style_from": style_box}],
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    field = json.loads(report.read_text())["fields"][0]

    own = _mask_metrics(orig, bg, box)
    style = _mask_metrics(orig, bg, style_box)
    # Fixture precondition: the two references genuinely disagree.
    assert style["cap_height"] < own["cap_height"] * 0.75, (style, own)
    assert style["median_gap"] > own["median_gap"] + 4.0, (style, own)

    assert field["reference"]["source"] == "own", field["reference"]
    assert field["measured"]["cap_height"] == own["cap_height"]
    assert abs(field["measured"]["letter_spacing"] - own["median_gap"]) <= 1.0

    rendered = np.asarray(Image.open(out).convert("RGB")).astype(int)
    new_ink = _region(_diff(rendered, bg) > INK_DIFF, box)
    ys, _xs = np.nonzero(new_ink)
    rendered_cap = int(ys.max() - ys.min() + 1)
    runs = _ink_runs(rendered.mean(axis=2), box)
    gaps = [runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1)]

    assert abs(rendered_cap - own["cap_height"]) <= 0.10 * own["cap_height"], (
        rendered_cap, own["cap_height"], style["cap_height"],
    )
    assert abs(np.median(gaps) - own["median_gap"]) <= 2.0, (gaps, own["median_gap"])
    assert np.median(gaps) < style["median_gap"] - 4.0, (gaps, style["median_gap"])


def test_font_never_shrinks_below_ninety_percent_of_source_cap(tmp_path):
    """An overflowing replacement keeps 90% of the source cap and says so.

    The box held a string at the source cap, so an overflow means the new
    glyphs are wider — not that the type was too big. Shrinking to fit is what
    produced digits a third shorter than the line they sit in, so the floor
    holds and the overflow is reported instead of clipped away silently.
    """
    font_path = _font_path()
    font = ImageFont.truetype(font_path, 60)
    bg = _background()
    img = Image.fromarray(bg.copy())
    draw = ImageDraw.Draw(img)
    # Narrow source glyphs, wide replacement glyphs, same length.
    number = "1111111111"
    draw.text((TEXT_X, 150), number, font=font, fill=INK)
    box = _box_for(draw, font, number, 150)
    box[0] += 4
    box[2] -= 4
    src = tmp_path / "floor.png"
    img.save(src)
    orig = np.asarray(Image.open(src).convert("RGB"))

    own = _mask_metrics(orig, bg, box)
    assert own["ink_width"] <= box[2] - box[0], own  # source fits its own box

    proc, out, report = _edit(
        {"src": src, "tmp": tmp_path},
        [{"box": box, "text": "0000000000"}],
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    field = json.loads(report.read_text())["fields"][0]

    rendered = np.asarray(Image.open(out).convert("RGB")).astype(int)
    new_ink = _region(_diff(rendered, bg) > INK_DIFF, box)
    ys, _ = np.nonzero(new_ink)
    rendered_cap = int(ys.max() - ys.min() + 1)

    assert rendered_cap >= 0.90 * own["cap_height"], (
        f"font shrank to cap {rendered_cap} from a measured source cap of "
        f"{own['cap_height']} (floor {0.9 * own['cap_height']:.1f})"
    )
    assert field["fit"]["floor_cap"] >= 0.90 * own["cap_height"]
    # Either it fits, or the report says it does not — never a silent clip.
    rx0, ry0, rx1, ry1 = field["rendered_bbox"]
    inside = box[0] <= rx0 and rx1 <= box[2] and box[1] <= ry0 and ry1 <= box[3]
    assert inside == bool(field["fit"]["fits"]), (inside, field["fit"])
    assert inside == bool(field["ok"]), (inside, field["ok"])


def test_vacated_band_and_surrounding_background_are_both_bounded(tmp_path):
    """The two background bounds, asserted separately.

    A single "box background" figure averages two regions that pull in opposite
    directions — the band that was rebuilt (which must blend into its
    surroundings) and the panel around it (which must not be repainted at all).
    Dilation radius 2 clears the first and fails the second at any radius that
    smears further, so both are pinned here on their own terms.
    """
    font_path = _font_path()
    font = ImageFont.truetype(font_path, 44)
    bg = _background()
    img = Image.fromarray(bg.copy())
    draw = ImageDraw.Draw(img)
    draw.text((TEXT_X, 24), "JOSIE BRUIN", font=font, fill=INK)
    style_box = _box_for(draw, font, "JOSIE BRUIN", 24)
    number = "9999999999"
    draw.text((TEXT_X, 150), number, font=font, fill=INK)
    box = _box_for(draw, font, number, 150)

    # Paint the pale ringing band an image model leaves around its glyphs:
    # without it the box background is exactly what the estimator reconstructs
    # and the vacated-band bound has nothing to catch.
    arr = np.asarray(img).astype(int)
    ink = np.abs(arr - bg).max(axis=2) > INK_DIFF
    fringe = _dilate(ink, 3) & ~ink
    arr[fringe] = np.clip(bg[fringe] + 10, 0, 255)
    img = Image.fromarray(arr.astype(np.uint8))
    src = tmp_path / "bands.png"
    img.save(src)

    proc, out, _ = _edit(
        {"src": src, "tmp": tmp_path},
        # A shorter replacement, so the vacated ring around the old glyphs stays
        # exposed instead of being covered by the new ink.
        [{"box": box, "text": "7382", "style_from": style_box}],
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"

    orig = np.asarray(Image.open(src).convert("RGB")).astype(int)
    edited = np.asarray(Image.open(out).convert("RGB")).astype(int)
    inside = _box_mask(box)
    old_ink = _region(_diff(orig, bg) > INK_DIFF, box)
    # Dark-only, so a pale remnant of the old rim counts as "still there" rather
    # than as newly drawn ink.
    new_ink = _region(edited.mean(axis=2) < 110, box)
    vacated = _region(fringe, box) & ~_dilate(new_ink, 3)
    # The panel immediately outside the band — the only fair reference for
    # "blends into its surroundings" on a ramp.
    surrounding = inside & _dilate(vacated, 2) & ~_region(fringe, box) & ~new_ink
    # The removal repaints the ink mask dilated by 2px on top of the glyph's own
    # anti-aliased halo, so "away from the old glyphs" starts beyond that reach.
    away = inside & ~_dilate(old_ink, 4) & ~_dilate(new_ink, 2)
    assert vacated.sum() > 200, "fixture precondition: vacated band"
    assert surrounding.sum() > 200, "fixture precondition: surrounding panel"
    assert away.sum() > 200, "fixture precondition: background away from old ink"

    band = edited[vacated].mean(axis=1)
    surround = edited[surrounding].mean(axis=1)
    delta = float(band.mean() - surround.mean())
    assert abs(delta) <= 6.0, f"vacated band sits {delta:+.2f} from its surroundings"

    drift = _diff(edited, orig)[away]
    assert drift.mean() <= 3.0, f"panel away from the old ink drifted by {drift.mean():.2f}"
    assert np.percentile(drift, 95) <= 12.0, (
        f"panel away from the old ink p95 {np.percentile(drift, 95):.1f}"
    )

    outside = ~inside
    assert np.abs(edited - orig).max(axis=2)[outside].max() == 0


def _assert_rejected(proc, out: Path, needle: str):
    assert proc.returncode != 0
    assert not out.exists(), "a rejected edit must not write an output image"
    assert needle in (proc.stderr + proc.stdout).lower(), proc.stderr


def test_out_of_bounds_box_exits_nonzero(panel):
    proc, out, _ = _edit(panel, [{"box": [W - 50, 10, W + 40, 60], "text": "X"}])
    _assert_rejected(proc, out, "bounds")


def test_empty_text_exits_nonzero(panel):
    proc, out, _ = _edit(panel, [{"box": panel["boxes"]["number"], "text": "  "}])
    _assert_rejected(proc, out, "text")


def test_unreadable_font_exits_nonzero(panel):
    missing = panel["tmp"] / "no-such-font.ttf"
    proc, out, _ = _edit(
        panel, [{"box": panel["boxes"]["number"], "text": "1", "font": str(missing)}])
    _assert_rejected(proc, out, "font")
