"""Generate N pixelization variants of one stored raw, with no SD round-trip.

This module implements the variant-generation half of S3 (issue #31): given
one raw PNG (e.g. one already saved by pixel_art_style_lock's "ComfyUI-raw"
SaveImage branch, S1/#29, or selected by generate_candidates, S2/#30), produce
N styled outputs by varying pixel_size / palette_hex / dither across a small
set of presets — using the pure-PIL helpers in comfyui_nodes.palette_lock
directly (pixelate() + snap_to_palette()), not a ComfyUI workflow submission.
Because there's no SD sampling step, this is fast (milliseconds per variant)
and runs outside ComfyUI's venv.

Variant selection (S4/S6) and manifest fields for the chosen variant (S5)
are explicitly out of scope here — this module only produces files on disk
plus a small JSON index, mirroring candidate_generator.py's index.json
convention.
"""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from PIL import Image

from comfyui_nodes.palette_lock import pixelate, snap_to_palette

# Default preset variants (used when the caller doesn't supply its own list).
# Each preset overrides only the keys it cares about; any key omitted from a
# preset falls back to generate_variants()'s pixel_size/palette_hex/dither
# arguments. Three presets by default, per the issue #31 acceptance criteria:
# one "as today" (no dither, default pixel size), one finer pixel grid, and
# one with dithering enabled to soften banding.
DEFAULT_VARIANT_PRESETS: List[Dict[str, Any]] = [
    {"name": "default", "dither": "none"},
    {"name": "fine", "pixel_size_scale": 0.5, "dither": "none"},
    {"name": "dithered", "dither": "floyd_steinberg"},
]


@dataclass
class VariantResult:
    """Result for a single generated pixelization variant."""

    name: str
    pixel_size: int
    palette_hex: str
    dither: str
    output_path: Path
    success: bool = True
    error: Optional[str] = None


@dataclass
class VariantBatchResult:
    """Result of a generate_variants() call."""

    raw_path: Path
    output_dir: Path
    index_path: Path
    variants: List[VariantResult] = field(default_factory=list)

    @property
    def succeeded(self) -> List[VariantResult]:
        return [v for v in self.variants if v.success]

    @property
    def failed(self) -> List[VariantResult]:
        return [v for v in self.variants if not v.success]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_path": str(self.raw_path),
            "output_dir": str(self.output_dir),
            "index_path": str(self.index_path),
            "requested": len(self.variants),
            "succeeded": len(self.succeeded),
            "failed": len(self.failed),
            "variants": [
                {
                    "name": v.name,
                    "pixel_size": v.pixel_size,
                    "palette_hex": v.palette_hex,
                    "dither": v.dither,
                    "output_path": str(v.output_path),
                    "success": v.success,
                    "error": v.error,
                }
                for v in self.variants
            ],
        }


def _parse_palette_hex_list(palette_hex: str) -> List[tuple]:
    from comfyui_nodes.palette_lock import _parse_palette_hex

    return _parse_palette_hex(palette_hex)


def _resolve_preset_pixel_size(preset: Dict[str, Any], base_pixel_size: int) -> int:
    """A preset may give an absolute "pixel_size" or a relative "pixel_size_scale"
    applied to the caller's base pixel_size (rounded, floored at 1)."""
    if "pixel_size" in preset:
        return int(preset["pixel_size"])
    scale = preset.get("pixel_size_scale", 1.0)
    return max(1, round(base_pixel_size * scale))


def generate_variants(
    raw_path: Path,
    output_dir: Path,
    pixel_size: int = 4,
    palette_hex: str = "",
    dither: str = "none",
    presets: Optional[Sequence[Dict[str, Any]]] = None,
    asset_name: Optional[str] = None,
) -> VariantBatchResult:
    """Generate len(presets) (default 3) styled variants of one raw PNG.

    Loads ``raw_path`` once, then for each preset in ``presets`` (default
    DEFAULT_VARIANT_PRESETS) calls pixelate() + snap_to_palette() directly —
    no ComfyUI workflow submission and no SD sampling, so this is fast and
    runs entirely in pure PIL.

    Args:
        raw_path: Path to the stored raw PNG (e.g. from the "ComfyUI-raw"
            SaveImage branch, S1/#29, or a candidate from generate_candidates,
            S2/#30).
        output_dir: Directory the styled variant PNGs (and index.json) are
            written to. Created if missing.
        pixel_size: Base pixel_size used by presets that don't specify their
            own absolute pixel_size (default 4, matching PaletteLockPixelSnap's
            node default).
        palette_hex: Comma-separated #RRGGBB palette, required (no
            studio-wide default — see issue #23). Presets may override this
            per-variant via a "palette_hex" key.
        dither: Base dither mode ("none" or "floyd_steinberg") used by presets
            that don't specify their own "dither" key.
        presets: Sequence of preset dicts, each with a unique "name" and
            optional overrides ("pixel_size", "pixel_size_scale", "palette_hex",
            "dither"). Defaults to DEFAULT_VARIANT_PRESETS (3 presets).
        asset_name: Optional logical asset name, recorded in the index for
            convenience; purely informational.

    Returns:
        VariantBatchResult with per-variant success/path info and the path
        to the written index.json.
    """
    if not palette_hex:
        raise ValueError("palette_hex is required (no studio-wide default — see issue #23)")

    presets = list(presets) if presets is not None else DEFAULT_VARIANT_PRESETS
    if not presets:
        raise ValueError("presets must contain at least one preset")

    raw_path = Path(raw_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    result = VariantBatchResult(
        raw_path=raw_path,
        output_dir=output_dir,
        index_path=output_dir / "variants_index.json",
    )

    raw_image = Image.open(raw_path).convert("RGB")
    stem = raw_path.stem

    for preset in presets:
        name = preset.get("name", "variant")
        variant_pixel_size = _resolve_preset_pixel_size(preset, pixel_size)
        variant_palette_hex = preset.get("palette_hex", palette_hex)
        variant_dither = preset.get("dither", dither)
        output_path = output_dir / f"{stem}_{name}.png"

        try:
            colors = _parse_palette_hex_list(variant_palette_hex)
            styled = pixelate(raw_image, variant_pixel_size)
            styled = snap_to_palette(styled, colors, dither=variant_dither)
            styled.save(output_path)

            result.variants.append(
                VariantResult(
                    name=name,
                    pixel_size=variant_pixel_size,
                    palette_hex=variant_palette_hex,
                    dither=str(variant_dither),
                    output_path=output_path,
                    success=True,
                )
            )
        except Exception as exc:
            result.variants.append(
                VariantResult(
                    name=name,
                    pixel_size=variant_pixel_size,
                    palette_hex=variant_palette_hex,
                    dither=str(variant_dither),
                    output_path=output_path,
                    success=False,
                    error=str(exc),
                )
            )

    _write_index(result, asset_name)
    return result


def _write_index(result: VariantBatchResult, asset_name: Optional[str]) -> None:
    index_data = {
        "asset_name": asset_name,
        "raw_path": str(result.raw_path),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "variants": [
            {
                "name": v.name,
                "pixel_size": v.pixel_size,
                "palette_hex": v.palette_hex,
                "dither": v.dither,
                "output_path": str(v.output_path) if v.success else None,
                "success": v.success,
                "error": v.error,
            }
            for v in result.variants
        ],
    }
    tmp_path = result.index_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(index_data, indent=2), encoding="utf-8")
    tmp_path.replace(result.index_path)
