"""Tests for the integer nearest-neighbor upscale custom node (issue #25)"""
from PIL import Image

from comfyui_nodes.upscale import nearest_integer_upscale


def test_noop_for_scale_one():
    img = Image.new("RGB", (4, 4), (10, 20, 30))
    assert nearest_integer_upscale(img, scale=1) is img


def test_upscale_produces_exact_size():
    img = Image.new("RGB", (4, 4), (10, 20, 30))
    result = nearest_integer_upscale(img, scale=4)
    assert result.size == (16, 16)


def test_upscale_introduces_no_new_colors():
    img = Image.new("RGB", (2, 2))
    img.putpixel((0, 0), (255, 0, 0))
    img.putpixel((1, 0), (0, 255, 0))
    img.putpixel((0, 1), (0, 0, 255))
    img.putpixel((1, 1), (255, 255, 0))
    result = nearest_integer_upscale(img, scale=8)
    assert set(result.getdata()) == {(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)}


def test_upscale_keeps_each_source_pixel_as_a_flat_block():
    img = Image.new("RGB", (2, 1))
    img.putpixel((0, 0), (255, 0, 0))
    img.putpixel((1, 0), (0, 255, 0))
    result = nearest_integer_upscale(img, scale=4)
    left_block = [result.getpixel((x, y)) for x in range(4) for y in range(4)]
    right_block = [result.getpixel((x, y)) for x in range(4, 8) for y in range(4)]
    assert set(left_block) == {(255, 0, 0)}
    assert set(right_block) == {(0, 255, 0)}
