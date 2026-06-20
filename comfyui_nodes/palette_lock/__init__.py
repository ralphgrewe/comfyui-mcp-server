"""Palette-lock + pixel-snap post-step for the studio's pixel-art style-lock pipeline.

ComfyUI's built-in ``ImageQuantize`` (comfy_extras/nodes_post_processing.py) always
*derives* its palette from the input image (``im.quantize(colors=colors)``), so it can
only steer toward a look, not enforce one. This node uses the same Pillow primitive
(``Image.quantize(palette=...)``) but against a caller-supplied fixed palette, so every
output is snapped onto the art bible's exact hex table — see issue #23.
"""

from PIL import Image

# torch/numpy are only available inside ComfyUI's own venv (this node is symlinked
# into ComfyUI's custom_nodes/, not run from comfyui-mcp's lightweight venv), so they
# are imported lazily in PaletteLockPixelSnap.execute rather than at module level —
# that keeps the pure PIL helpers below importable (and unit-testable) from either venv.


def _parse_palette_hex(palette_hex: str):
    colors = []
    for token in palette_hex.split(","):
        token = token.strip().lstrip("#")
        if len(token) != 6:
            continue
        colors.append(tuple(int(token[i : i + 2], 16) for i in (0, 2, 4)))
    if not colors:
        raise ValueError(
            "palette_hex must be a comma-separated list of #RRGGBB colors, "
            f"got {palette_hex!r}"
        )
    if len(colors) > 256:
        raise ValueError(f"palette_hex has {len(colors)} colors; PIL palettes max out at 256")
    return colors


def _palette_image(colors):
    """Build a PIL 'P' mode image whose palette is exactly ``colors``, in order.

    PIL 'P' palettes always have 256 slots. Padding the unused tail with (0, 0, 0)
    would silently introduce pure black as a 257th-color candidate that
    Image.quantize(palette=...) is free to snap onto — defeating the whole point
    of an *enforced* palette. Padding by repeating the given colors instead means
    every slot maps back to a color already in ``colors``, so no new colors leak in.
    """
    pal_im = Image.new("P", (1, 1))
    flat = []
    while len(flat) < 768:
        flat.extend(colors[len(flat) // 3 % len(colors)])
    pal_im.putpalette(flat[:768])
    return pal_im


def snap_to_palette(image: Image.Image, colors) -> Image.Image:
    """Deterministically remap every pixel to the nearest color in ``colors`` (no dither)."""
    pal_im = _palette_image(colors)
    quantized = image.convert("RGB").quantize(palette=pal_im, dither=Image.Dither.NONE)
    return quantized.convert("RGB")


def pixelate(image: Image.Image, pixel_size: int) -> Image.Image:
    """Downscale by ``pixel_size`` with box-averaging, then nearest-neighbor back up.

    Box-averaging first means each output block reflects the dominant color of that
    region before snapping, rather than an arbitrary single sampled pixel.
    """
    if pixel_size <= 1:
        return image
    width, height = image.size
    small_size = (max(1, width // pixel_size), max(1, height // pixel_size))
    small = image.resize(small_size, Image.Resampling.BOX)
    return small.resize((width, height), Image.Resampling.NEAREST)


class PaletteLockPixelSnap:
    """Snap an image to a fixed hex palette and crisp it up with a pixel-snap pass."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "palette_hex": (
                    "STRING",
                    {
                        "multiline": False,
                        "default": "",
                        "tooltip": "Comma-separated #RRGGBB colors, e.g. '#1A1A22,#FAD4E4,#FFFFFF'.",
                    },
                ),
                "pixel_size": (
                    "INT",
                    {"default": 4, "min": 1, "max": 64, "step": 1},
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "image/postprocessing"

    def execute(self, image, palette_hex: str, pixel_size: int):
        import numpy as np
        import torch

        colors = _parse_palette_hex(palette_hex)
        result = torch.zeros_like(image)
        for i in range(image.shape[0]):
            frame = Image.fromarray((image[i].cpu().numpy() * 255).astype(np.uint8), mode="RGB")
            frame = pixelate(frame, pixel_size)
            frame = snap_to_palette(frame, colors)
            result[i] = torch.from_numpy(np.asarray(frame, dtype=np.float32) / 255.0)
        return (result,)


NODE_CLASS_MAPPINGS = {"PaletteLockPixelSnap": PaletteLockPixelSnap}
NODE_DISPLAY_NAME_MAPPINGS = {"PaletteLockPixelSnap": "Palette Lock + Pixel Snap"}
