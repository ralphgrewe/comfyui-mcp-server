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


# Public string names accepted by ``snap_to_palette``'s ``dither`` arg, mapped to
# PIL's Image.Dither enum. "none" is the original (and still default) hard-snap
# behavior — see issue #23. "floyd_steinberg" enables PIL's standard error-diffusion
# dither, which softens color banding at the cost of no longer mapping every pixel
# to a single nearest palette color (output pixels are still drawn only from
# ``colors``, just interleaved to approximate intermediate tones).
DITHER_MODES = {
    "none": Image.Dither.NONE,
    "floyd_steinberg": Image.Dither.FLOYDSTEINBERG,
}


def _resolve_dither(dither):
    """Accept a DITHER_MODES key (str), a PIL.Image.Dither member, or None (-> NONE)."""
    if dither is None:
        return Image.Dither.NONE
    if isinstance(dither, Image.Dither):
        return dither
    try:
        return DITHER_MODES[str(dither).lower()]
    except KeyError:
        raise ValueError(
            f"dither must be one of {sorted(DITHER_MODES)} or a PIL.Image.Dither "
            f"member, got {dither!r}"
        )


def snap_to_palette(image: Image.Image, colors, dither=Image.Dither.NONE) -> Image.Image:
    """Remap every pixel of ``image`` onto the nearest color(s) in ``colors``.

    ``dither`` defaults to no dither (the original, deterministic hard-snap
    behavior from issue #23: every pixel maps to exactly one nearest palette
    color, identical output for identical input). Pass "floyd_steinberg" (or
    ``Image.Dither.FLOYDSTEINBERG``) to enable error-diffusion dithering, which
    softens visible color banding by interleaving palette colors — see issue #31.
    """
    pal_im = _palette_image(colors)
    resolved_dither = _resolve_dither(dither)
    quantized = image.convert("RGB").quantize(palette=pal_im, dither=resolved_dither)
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
            },
            "optional": {
                "dither": (
                    list(DITHER_MODES),
                    {
                        "default": "none",
                        "tooltip": "'none' = original hard-snap (issue #23); "
                        "'floyd_steinberg' = error-diffusion dither to soften banding (issue #31).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "image/postprocessing"

    def execute(self, image, palette_hex: str, pixel_size: int, dither: str = "none"):
        import numpy as np
        import torch

        colors = _parse_palette_hex(palette_hex)
        resolved_dither = _resolve_dither(dither)
        result = torch.zeros_like(image)
        for i in range(image.shape[0]):
            frame = Image.fromarray((image[i].cpu().numpy() * 255).astype(np.uint8), mode="RGB")
            frame = pixelate(frame, pixel_size)
            frame = snap_to_palette(frame, colors, dither=resolved_dither)
            result[i] = torch.from_numpy(np.asarray(frame, dtype=np.float32) / 255.0)
        return (result,)


NODE_CLASS_MAPPINGS = {"PaletteLockPixelSnap": PaletteLockPixelSnap}
NODE_DISPLAY_NAME_MAPPINGS = {"PaletteLockPixelSnap": "Palette Lock + Pixel Snap"}
