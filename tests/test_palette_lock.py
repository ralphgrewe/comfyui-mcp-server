"""Tests for the palette-lock + pixel-snap custom node (issue #23)"""
import pytest
from PIL import Image

from comfyui_nodes.palette_lock import _parse_palette_hex, pixelate, snap_to_palette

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
