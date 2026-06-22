"""Tests for the pixel_art_post_process workflow graph (issue #31).

Verifies the post-process-only workflow has NO SD generation nodes
(checkpoint loader, sampler, VAE, CLIP, ControlNet) and wires
LoadImage(raw) -> PaletteLockPixelSnap -> upscale branch -> re-snap ->
SaveImage, mirroring the styled-final branch of pixel_art_style_lock.json
(see test_pixel_art_style_lock_workflow.py) but starting from a stored
raw PNG instead of VAEDecode output.
"""
import json
from pathlib import Path

WORKFLOW_PATH = (
    Path(__file__).resolve().parent.parent / "workflows" / "pixel_art_post_process.json"
)

SD_CLASS_TYPES = {
    "CheckpointLoaderSimple",
    "KSampler",
    "VAEDecode",
    "VAEEncode",
    "CLIPTextEncode",
    "EmptyLatentImage",
    "LoraLoader",
    "ControlNetLoader",
    "ControlNetApplyAdvanced",
    "Canny",
}


def _load_workflow():
    with open(WORKFLOW_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _find_nodes_by_class(workflow, class_type):
    return {
        node_id: node
        for node_id, node in workflow.items()
        if node.get("class_type") == class_type
    }


def test_workflow_file_exists_and_loads():
    workflow = _load_workflow()
    assert isinstance(workflow, dict)
    assert len(workflow) > 0


def test_workflow_has_no_sd_generation_nodes():
    workflow = _load_workflow()
    present_class_types = {node.get("class_type") for node in workflow.values()}
    overlap = present_class_types & SD_CLASS_TYPES
    assert not overlap, f"Post-process-only workflow must not contain SD nodes, found: {overlap}"


def test_workflow_has_exactly_one_load_image_node():
    workflow = _load_workflow()
    load_nodes = _find_nodes_by_class(workflow, "LoadImage")
    assert len(load_nodes) == 1


def test_workflow_has_exactly_one_save_image_node():
    workflow = _load_workflow()
    save_nodes = _find_nodes_by_class(workflow, "SaveImage")
    assert len(save_nodes) == 1


def test_load_image_feeds_palette_lock_pixel_snap_directly():
    workflow = _load_workflow()
    load_nodes = _find_nodes_by_class(workflow, "LoadImage")
    load_node_id = next(iter(load_nodes))

    palette_nodes = _find_nodes_by_class(workflow, "PaletteLockPixelSnap")
    assert len(palette_nodes) == 2  # one before upscale, one re-snap after (matches style-lock)

    first_palette_nodes = [
        (node_id, node)
        for node_id, node in palette_nodes.items()
        if node["inputs"]["image"][0] == load_node_id
    ]
    assert len(first_palette_nodes) == 1


def test_save_image_is_fed_from_the_upscale_then_resnap_chain():
    workflow = _load_workflow()
    save_nodes = _find_nodes_by_class(workflow, "SaveImage")
    save_node = next(iter(save_nodes.values()))

    # SaveImage <- PaletteLockPixelSnap (re-snap) <- ComfySwitchNode (upscale pick)
    resnap_node_id = save_node["inputs"]["images"][0]
    resnap_node = workflow[resnap_node_id]
    assert resnap_node["class_type"] == "PaletteLockPixelSnap"

    switch_node_id = resnap_node["inputs"]["image"][0]
    switch_node = workflow[switch_node_id]
    assert switch_node["class_type"] == "ComfySwitchNode"

    on_true_id = switch_node["inputs"]["on_true"][0]
    on_false_id = switch_node["inputs"]["on_false"][0]
    assert workflow[on_true_id]["class_type"] == "ESRGANUpscale"
    assert workflow[on_false_id]["class_type"] == "IntegerUpscale"


def test_upscale_branches_are_fed_from_the_first_palette_lock_node():
    workflow = _load_workflow()
    load_nodes = _find_nodes_by_class(workflow, "LoadImage")
    load_node_id = next(iter(load_nodes))

    palette_nodes = _find_nodes_by_class(workflow, "PaletteLockPixelSnap")
    first_palette_node_id = next(
        node_id
        for node_id, node in palette_nodes.items()
        if node["inputs"]["image"][0] == load_node_id
    )

    esrgan_node = next(iter(_find_nodes_by_class(workflow, "ESRGANUpscale").values()))
    integer_node = next(iter(_find_nodes_by_class(workflow, "IntegerUpscale").values()))
    assert esrgan_node["inputs"]["image"][0] == first_palette_node_id
    assert integer_node["inputs"]["image"][0] == first_palette_node_id


def test_palette_lock_nodes_expose_dither_param():
    workflow = _load_workflow()
    palette_nodes = _find_nodes_by_class(workflow, "PaletteLockPixelSnap")
    for node in palette_nodes.values():
        assert "dither" in node["inputs"]


def test_no_node_in_workflow_is_a_checkpoint_or_sampler():
    """Belt-and-suspenders: walk every node and assert none is SD-related,
    independent of the SD_CLASS_TYPES set check above."""
    workflow = _load_workflow()
    for node in workflow.values():
        class_type = node.get("class_type", "")
        assert "Sampler" not in class_type
        assert "Checkpoint" not in class_type
        assert class_type not in ("VAEDecode", "VAEEncode", "CLIPTextEncode")
