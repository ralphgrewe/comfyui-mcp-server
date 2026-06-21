"""Upscale-to-in-game-resolution post-step for the pixel-art style-lock pipeline — see issue #25.

Both art-bibles describe "generate larger than native, downscale in Godot" as the scale
path; this gives a cleaner, controlled alternative: scale *up* to in-game resolution
inside the workflow instead. Two branches:

- ``IntegerUpscale`` — exact-integer nearest-neighbor upscale (every source pixel becomes
  an NxN block of the same color, no blending). Default path; keeps pixel-art edges
  crisp and never introduces colors outside the locked palette.
- ``ESRGANUpscale`` — a learned upscaler (Real-ESRGAN-compatible). Wraps ComfyUI's own
  built-in ``UpscaleModelLoader``/``ImageUpscaleWithModel`` (``comfy_extras/nodes_upscale_model.py``)
  rather than reimplementing model loading/tiled-scale inference, but exposes
  ``model_name`` as a plain STRING instead of their COMBO (which lists installed
  ``models/upscale_models/*`` files): a COMBO input is validated against that list at
  *workflow-submission* time, before ComfyUI's lazy evaluation ever gets a chance to skip
  the branch — so with no model installed, the static graph would fail validation even
  when this branch is meant to be bypassed. A STRING input defers that lookup to
  execution time, inside the branch the lazy ``ComfySwitchNode`` (in the workflow JSON)
  only reaches when actually selected.

Selected via the workflow's lazy ``ComfySwitchNode``, so the unused branch never executes.
"""

from PIL import Image

# torch/numpy are only available inside ComfyUI's own venv (this node is symlinked
# into ComfyUI's custom_nodes/, not run from comfyui-mcp's lightweight venv), so they
# are imported lazily in IntegerUpscale.execute rather than at module level — that keeps
# the pure PIL helper below importable (and unit-testable) from either venv.


def nearest_integer_upscale(image: Image.Image, scale: int) -> Image.Image:
    """Scale ``image`` up by an exact integer factor with nearest-neighbor sampling.

    Every source pixel becomes a ``scale`` x ``scale`` block of its own color — no
    blending, no new colors — so a palette already locked by ``PaletteLockPixelSnap``
    (#23) stays exactly on-palette after this runs.
    """
    if scale <= 1:
        return image
    width, height = image.size
    return image.resize((width * scale, height * scale), Image.Resampling.NEAREST)


class IntegerUpscale:
    """Crisp, palette-preserving integer-factor nearest-neighbor upscale."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "scale": (
                    "INT",
                    {"default": 1, "min": 1, "max": 16, "step": 1},
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "image/upscaling"

    def execute(self, image, scale: int):
        import numpy as np
        import torch

        if scale <= 1:
            return (image,)

        height, width = image.shape[1], image.shape[2]
        result = torch.zeros((image.shape[0], height * scale, width * scale, image.shape[3]), dtype=image.dtype)
        for i in range(image.shape[0]):
            frame = Image.fromarray((image[i].cpu().numpy() * 255).astype(np.uint8), mode="RGB")
            frame = nearest_integer_upscale(frame, scale)
            result[i] = torch.from_numpy(np.asarray(frame, dtype=np.float32) / 255.0)
        return (result,)


class ESRGANUpscale:
    """Real-ESRGAN-compatible model upscale, with a STRING (not COMBO) model filename.

    Reuses ComfyUI's own ``UpscaleModelLoader``/``ImageUpscaleWithModel`` for the actual
    loading and tiled-scale inference — only the input type changes, so a missing model
    file surfaces as a runtime error inside this node (reached only when the workflow's
    ``ComfySwitchNode`` actually selects this branch) instead of failing graph validation
    for everyone, including callers who never asked for this branch.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model_name": (
                    "STRING",
                    {
                        "multiline": False,
                        "default": "",
                        "tooltip": "Filename of a model in ComfyUI's models/upscale_models/ dir.",
                    },
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "image/upscaling"

    def execute(self, image, model_name: str):
        from comfy_extras.nodes_upscale_model import ImageUpscaleWithModel, UpscaleModelLoader

        (upscale_model,) = UpscaleModelLoader.execute(model_name).result
        (result,) = ImageUpscaleWithModel.execute(upscale_model, image).result
        return (result,)


NODE_CLASS_MAPPINGS = {"IntegerUpscale": IntegerUpscale, "ESRGANUpscale": ESRGANUpscale}
NODE_DISPLAY_NAME_MAPPINGS = {
    "IntegerUpscale": "Integer Nearest-Neighbor Upscale",
    "ESRGANUpscale": "Real-ESRGAN Upscale (STRING model name)",
}
