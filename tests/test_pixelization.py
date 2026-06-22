"""Tests for the N-pixelization-variants helper (issue #31).

generate_variants() must produce N (default 3) styled outputs from one raw
PNG using only the pure-PIL helpers (pixelate/snap_to_palette) — no ComfyUI
workflow submission, no SD step — so it stays fast and unit-testable.
"""
import json

import pytest
from PIL import Image

from pixelization import (
    DEFAULT_VARIANT_PRESETS,
    generate_variants,
)

UNICORN_PALETTE_HEX = "#1A1A22,#FAD4E4,#FFFFFF,#E8E4F0,#FF9ECF,#B89CF2,#FFD66B,#2B2B36"


def _make_raw_png(tmp_path, size=16):
    img = Image.new("RGB", (size, size))
    for y in range(size):
        for x in range(size):
            img.putpixel((x, y), (x * 16 % 256, y * 16 % 256, (x + y) * 8 % 256))
    raw_path = tmp_path / "raw.png"
    img.save(raw_path)
    return raw_path


def test_generate_variants_default_count_is_three(tmp_path):
    raw_path = _make_raw_png(tmp_path)
    output_dir = tmp_path / "out"

    result = generate_variants(
        raw_path=raw_path,
        output_dir=output_dir,
        pixel_size=4,
        palette_hex=UNICORN_PALETTE_HEX,
    )

    assert len(result.variants) == len(DEFAULT_VARIANT_PRESETS) == 3
    assert len(result.succeeded) == 3
    assert len(result.failed) == 0


def test_generate_variants_writes_one_output_file_per_variant(tmp_path):
    raw_path = _make_raw_png(tmp_path)
    output_dir = tmp_path / "out"

    result = generate_variants(
        raw_path=raw_path,
        output_dir=output_dir,
        pixel_size=4,
        palette_hex=UNICORN_PALETTE_HEX,
    )

    for variant in result.variants:
        assert variant.output_path.exists()
        with Image.open(variant.output_path) as img:
            assert img.size == (16, 16)


def test_generate_variants_writes_index_json(tmp_path):
    raw_path = _make_raw_png(tmp_path)
    output_dir = tmp_path / "out"

    result = generate_variants(
        raw_path=raw_path,
        output_dir=output_dir,
        pixel_size=4,
        palette_hex=UNICORN_PALETTE_HEX,
        asset_name="task-plate",
    )

    assert result.index_path.exists()
    data = json.loads(result.index_path.read_text())
    assert data["asset_name"] == "task-plate"
    assert len(data["variants"]) == 3
    assert all(v["success"] for v in data["variants"])


def test_generate_variants_outputs_only_use_palette_colors(tmp_path):
    raw_path = _make_raw_png(tmp_path)
    output_dir = tmp_path / "out"

    result = generate_variants(
        raw_path=raw_path,
        output_dir=output_dir,
        pixel_size=4,
        palette_hex=UNICORN_PALETTE_HEX,
    )

    from comfyui_nodes.palette_lock import _parse_palette_hex

    colors = set(_parse_palette_hex(UNICORN_PALETTE_HEX))
    for variant in result.variants:
        with Image.open(variant.output_path) as img:
            assert set(img.convert("RGB").getdata()).issubset(colors)


def test_generate_variants_produces_distinct_outputs_across_presets(tmp_path):
    """The default presets vary pixel_size/dither, so at least two of the
    three default variants should differ from each other for a non-trivial
    input image."""
    raw_path = _make_raw_png(tmp_path)
    output_dir = tmp_path / "out"

    result = generate_variants(
        raw_path=raw_path,
        output_dir=output_dir,
        pixel_size=4,
        palette_hex=UNICORN_PALETTE_HEX,
    )

    contents = []
    for variant in result.variants:
        with Image.open(variant.output_path) as img:
            contents.append(list(img.convert("RGB").getdata()))

    assert any(contents[i] != contents[j] for i in range(3) for j in range(i + 1, 3))


def test_generate_variants_requires_palette_hex(tmp_path):
    raw_path = _make_raw_png(tmp_path)
    output_dir = tmp_path / "out"

    with pytest.raises(ValueError):
        generate_variants(raw_path=raw_path, output_dir=output_dir, palette_hex="")


def test_generate_variants_supports_custom_presets(tmp_path):
    raw_path = _make_raw_png(tmp_path)
    output_dir = tmp_path / "out"

    custom_presets = [
        {"name": "a", "pixel_size": 2, "dither": "none"},
        {"name": "b", "pixel_size": 8, "dither": "floyd_steinberg"},
    ]
    result = generate_variants(
        raw_path=raw_path,
        output_dir=output_dir,
        palette_hex=UNICORN_PALETTE_HEX,
        presets=custom_presets,
    )

    assert len(result.variants) == 2
    names = {v.name for v in result.variants}
    assert names == {"a", "b"}


def test_generate_variants_is_fast_no_sd_dependency(tmp_path):
    """Sanity check that this module has no ComfyUI client / requests
    dependency for the core variant-generation path (no SD round-trip)."""
    import pixelization

    assert not hasattr(pixelization, "comfyui_client")
    # No HTTP client import at module level (candidate_generator.py uses
    # `requests` for its ComfyUI round-trip; this module shouldn't need it).
    import inspect

    source = inspect.getsource(pixelization)
    assert "import requests" not in source
