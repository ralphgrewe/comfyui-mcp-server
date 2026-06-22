"""Tests for the pixel_art_style_lock workflow graph (issue #29).

Verifies that the workflow persists the raw, unmodified VAEDecode output
alongside the existing styled-final image, without altering the existing
styled-final save path.
"""
import json
from pathlib import Path

WORKFLOW_PATH = (
    Path(__file__).resolve().parent.parent / "workflows" / "pixel_art_style_lock.json"
)


def _load_workflow():
    with open(WORKFLOW_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _find_save_image_nodes(workflow):
    return {
        node_id: node
        for node_id, node in workflow.items()
        if node.get("class_type") == "SaveImage"
    }


def test_workflow_has_two_save_image_nodes():
    workflow = _load_workflow()
    save_nodes = _find_save_image_nodes(workflow)
    assert len(save_nodes) == 2


def test_raw_save_image_is_fed_directly_from_vae_decode():
    workflow = _load_workflow()
    save_nodes = _find_save_image_nodes(workflow)

    # The VAEDecode node (node 7) must feed exactly one SaveImage directly,
    # with no palette-snap/pixelate/upscale node in between.
    raw_nodes = [
        (node_id, node)
        for node_id, node in save_nodes.items()
        if node["inputs"]["images"][0] == "7"
    ]
    assert len(raw_nodes) == 1
    raw_node_id, raw_node = raw_nodes[0]
    assert raw_node["inputs"]["images"] == ["7", 0]


def test_raw_save_image_has_distinct_filename_prefix():
    workflow = _load_workflow()
    save_nodes = _find_save_image_nodes(workflow)

    raw_node = next(
        node for node in save_nodes.values() if node["inputs"]["images"][0] == "7"
    )
    styled_node = next(
        node for node in save_nodes.values() if node["inputs"]["images"][0] != "7"
    )

    raw_prefix = raw_node["inputs"]["filename_prefix"]
    styled_prefix = styled_node["inputs"]["filename_prefix"]

    assert raw_prefix != styled_prefix
    assert "raw" in raw_prefix.lower()


def test_styled_final_save_image_unchanged():
    """Regression: the pre-existing styled-final SaveImage (node 8) must still
    be wired to node 18 (re-snap after upscale) with the original prefix."""
    workflow = _load_workflow()
    node_8 = workflow["8"]
    assert node_8["class_type"] == "SaveImage"
    assert node_8["inputs"]["filename_prefix"] == "ComfyUI"
    assert node_8["inputs"]["images"] == ["18", 0]


def test_raw_branch_does_not_pass_through_any_palette_or_upscale_node():
    """The raw SaveImage's source (node 7) must not be downstream of
    PaletteLockPixelSnap, ESRGANUpscale, IntegerUpscale, or the upscale switch."""
    workflow = _load_workflow()
    save_nodes = _find_save_image_nodes(workflow)
    raw_node = next(
        node for node in save_nodes.values() if node["inputs"]["images"][0] == "7"
    )

    styling_class_types = {
        "PaletteLockPixelSnap",
        "ESRGANUpscale",
        "IntegerUpscale",
        "ComfySwitchNode",
    }

    # Walk backwards from the raw SaveImage's source node, following "inputs"
    # link references, to make sure no styling node is anywhere upstream.
    visited = set()
    frontier = [raw_node["inputs"]["images"][0]]
    while frontier:
        node_id = frontier.pop()
        if node_id in visited or node_id not in workflow:
            continue
        visited.add(node_id)
        node = workflow[node_id]
        assert node.get("class_type") not in styling_class_types, (
            f"Raw branch unexpectedly passes through styling node {node_id} "
            f"({node.get('class_type')})"
        )
        for value in node.get("inputs", {}).values():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str):
                frontier.append(value[0])


def test_vae_decode_feeds_both_the_raw_save_and_the_styled_pipeline():
    workflow = _load_workflow()
    node_7 = workflow["7"]
    assert node_7["class_type"] == "VAEDecode"

    consumers = [
        node_id
        for node_id, node in workflow.items()
        if node_id != "7"
        and any(
            isinstance(value, list) and value[0] == "7"
            for value in node.get("inputs", {}).values()
        )
    ]
    consumer_classes = {workflow[node_id]["class_type"] for node_id in consumers}
    assert "SaveImage" in consumer_classes
    assert "PaletteLockPixelSnap" in consumer_classes
