"""Tests for the palette-lock + pixel-snap custom node (issue #23, #31)"""
import pytest
from PIL import Image

from comfyui_nodes.palette_lock import (
    DITHER_MODES,
    _parse_palette_hex,
    _resolve_dither,
    pixelate,
    snap_to_palette,
)

UNICORN_PALETTE = [
    "#1A1A22", "#FAD4E4", "#FFFFFF", "#E8E4F0",
    "#FF9ECF", "#B89CF2", "#FFD66B", "#2B2B36",
]


def test_parse_palette_hex_accepts_hash_and_bare_forms():
    colors = _parse_palette_hex("#1A1A22, FAD4E4 ,#FFFFFF")
    assert colors == [(0x1A, 0x1A, 0x22), (0xFA, 0xD4, 0xE4), (0xFF, 0xFF, 0xFF)]


def test_parse_palette_hex_rejects_empty():
    with pytest.raises(ValueError):
        _parse_palette_hex("")


def test_snap_to_palette_maps_every_pixel_onto_the_given_colors():
    # A deliberately off-palette neon checkerboard, the exact failure mode from #19/#20.
    img = Image.new("RGB", (4, 4))
    for y in range(4):
        for x in range(4):
            img.putpixel((x, y), (0, 255, 0) if (x + y) % 2 == 0 else (255, 0, 255))

    colors = _parse_palette_hex(",".join(UNICORN_PALETTE))
    snapped = snap_to_palette(img, colors)

    dominant = set(snapped.getdata())
    assert dominant.issubset(set(colors))


def test_snap_to_palette_does_not_leak_padding_black():
    # Regression: a naive zero-padded 256-slot PIL palette makes pure black a free
    # "9th color" that nearest-match can snap to, even though it's not in our palette.
    img = Image.new("RGB", (4, 4), (10, 10, 12))  # near-black, but not pure black
    colors = _parse_palette_hex(",".join(UNICORN_PALETTE))  # darkest entry is #1A1A22
    snapped = set(snap_to_palette(img, colors).getdata())
    assert snapped == {(0x1A, 0x1A, 0x22)}
    assert (0, 0, 0) not in snapped


def test_snap_to_palette_is_deterministic():
    img = Image.new("RGB", (8, 8), (123, 45, 200))
    colors = _parse_palette_hex(",".join(UNICORN_PALETTE))
    first = list(snap_to_palette(img, colors).getdata())
    second = list(snap_to_palette(img, colors).getdata())
    assert first == second


def test_pixelate_produces_blocky_constant_regions():
    img = Image.new("RGB", (8, 8))
    for x in range(8):
        for y in range(8):
            img.putpixel((x, y), (x * 30, y * 30, 0))

    result = pixelate(img, pixel_size=4)
    # Each 4x4 block should be a single flat color after the box-down/nearest-up pass.
    block = [result.getpixel((x, y)) for x in range(4) for y in range(4)]
    assert len(set(block)) == 1


def test_pixelate_noop_for_pixel_size_one():
    img = Image.new("RGB", (4, 4), (10, 20, 30))
    assert list(pixelate(img, pixel_size=1).getdata()) == list(img.getdata())


# --- dither parameter (issue #31) ---------------------------------------


def _checkerboard_gradient(size=16):
    """A noisy gradient that forces nearest-color decisions to vary visibly
    between dithered and non-dithered output (a flat color wouldn't)."""
    img = Image.new("RGB", (size, size))
    for y in range(size):
        for x in range(size):
            img.putpixel((x, y), (x * 16 % 256, y * 16 % 256, (x + y) * 8 % 256))
    return img


def test_snap_to_palette_default_dither_is_none_unchanged_behavior():
    img = _checkerboard_gradient()
    colors = _parse_palette_hex(",".join(UNICORN_PALETTE))
    default_call = snap_to_palette(img, colors)
    explicit_none = snap_to_palette(img, colors, dither="none")
    explicit_enum = snap_to_palette(img, colors, dither=Image.Dither.NONE)
    assert list(default_call.getdata()) == list(explicit_none.getdata())
    assert list(default_call.getdata()) == list(explicit_enum.getdata())


def test_snap_to_palette_floyd_steinberg_changes_output_vs_none():
    img = _checkerboard_gradient()
    colors = _parse_palette_hex(",".join(UNICORN_PALETTE))
    none_result = list(snap_to_palette(img, colors, dither="none").getdata())
    dithered_result = list(snap_to_palette(img, colors, dither="floyd_steinberg").getdata())
    assert none_result != dithered_result


def test_snap_to_palette_dithered_output_still_only_uses_palette_colors():
    img = _checkerboard_gradient()
    colors = _parse_palette_hex(",".join(UNICORN_PALETTE))
    dithered = snap_to_palette(img, colors, dither="floyd_steinberg")
    assert set(dithered.getdata()).issubset(set(colors))


def test_resolve_dither_accepts_string_keys_and_enum_members_and_none():
    assert _resolve_dither("none") == Image.Dither.NONE
    assert _resolve_dither("NONE") == Image.Dither.NONE
    assert _resolve_dither("floyd_steinberg") == Image.Dither.FLOYDSTEINBERG
    assert _resolve_dither(Image.Dither.FLOYDSTEINBERG) == Image.Dither.FLOYDSTEINBERG
    assert _resolve_dither(None) == Image.Dither.NONE


def test_resolve_dither_rejects_unknown_string():
    with pytest.raises(ValueError):
        _resolve_dither("bogus_mode")


def test_dither_modes_mapping_is_exposed():
    assert DITHER_MODES["none"] == Image.Dither.NONE
    assert DITHER_MODES["floyd_steinberg"] == Image.Dither.FLOYDSTEINBERG


# --- pure-PIL importability (issue #31 acceptance criteria) -------------


def test_palette_lock_module_is_importable_without_torch_or_numpy():
    """The pure-PIL helpers must stay importable/runnable outside ComfyUI's
    venv (no torch/numpy at module level), so a future GUI (S6) can call
    them directly. We can't literally uninstall torch/numpy in this test
    venv, but we can assert the module itself never imported them at
    module scope (only PaletteLockPixelSnap.execute does, lazily)."""
    import comfyui_nodes.palette_lock as module

    assert "torch" not in vars(module)
    assert "np" not in vars(module)
    assert "numpy" not in vars(module)
