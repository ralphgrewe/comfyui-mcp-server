"""Tests for the generate_candidates MCP tool wrapper (tools/candidates.py).

Mocks workflow_manager / comfyui_client / defaults_manager, following the
patterns in test_job_tools.py, so no live ComfyUI server or MCP transport
is required.
"""

from unittest.mock import Mock, patch

import pytest
from mcp.server.fastmcp import FastMCP

from tools.candidates import register_candidate_tools


def _sample_workflow():
    return {
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 512, "batch_size": 1}},
        "6": {"class_type": "KSampler", "inputs": {"seed": 0, "steps": 20}},
        "7": {"class_type": "VAEDecode", "inputs": {}},
        "19": {"class_type": "SaveImage", "inputs": {"filename_prefix": "ComfyUI-raw", "images": ["7", 0]}},
    }


def _register_and_get_tool():
    mcp = FastMCP("test")

    workflow_manager = Mock()
    workflow_manager.load_workflow.return_value = _sample_workflow()
    workflow_manager.apply_workflow_overrides.side_effect = lambda wf, wid, overrides, dm: wf

    comfyui_client = Mock()
    comfyui_client.base_url = "http://localhost:8188"

    def _run_custom_workflow(workflow, preferred_output_keys=None, max_attempts=30):
        seed = workflow["6"]["inputs"]["seed"]
        prompt_id = f"prompt-{seed}"
        return {
            "filename": f"ComfyUI_{seed}.png",
            "subfolder": "",
            "folder_type": "output",
            "prompt_id": prompt_id,
            "raw_outputs": {
                "19": {"images": [{"filename": f"raw_{seed}.png", "subfolder": "", "type": "output"}]},
            },
            "submitted_workflow": workflow,
        }

    comfyui_client.run_custom_workflow.side_effect = _run_custom_workflow

    defaults_manager = Mock()

    register_candidate_tools(mcp, workflow_manager, comfyui_client, defaults_manager)
    return mcp, workflow_manager, comfyui_client


def _get_registered_fn(mcp, name):
    """Pull the underlying python function out of a FastMCP-registered tool."""
    tools = mcp._tool_manager._tools
    return tools[name].fn


def test_generate_candidates_tool_returns_n_candidates(tmp_path):
    mcp, workflow_manager, comfyui_client = _register_and_get_tool()
    fn = _get_registered_fn(mcp, "generate_candidates_tool")

    with patch("candidate_generator.requests.get") as mock_get:
        response = Mock()
        response.content = b"fake-bytes"
        response.raise_for_status = Mock()
        mock_get.return_value = response

        result = fn(
            workflow_id="pixel_art_style_lock",
            asset_name="task-plate",
            candidates_dir=str(tmp_path),
            count=5,
        )

    assert result["succeeded"] == 5
    assert result["requested"] == 5
    assert len(result["candidates"]) == 5
    assert len({c["seed"] for c in result["candidates"]}) == 5


def test_generate_candidates_tool_missing_workflow_returns_error(tmp_path):
    mcp = FastMCP("test")
    workflow_manager = Mock()
    workflow_manager.load_workflow.return_value = None
    comfyui_client = Mock()
    defaults_manager = Mock()

    register_candidate_tools(mcp, workflow_manager, comfyui_client, defaults_manager)
    fn = _get_registered_fn(mcp, "generate_candidates_tool")

    result = fn(
        workflow_id="does_not_exist",
        asset_name="task-plate",
        candidates_dir=str(tmp_path),
    )
    assert "error" in result


def test_generate_candidates_tool_ignores_seed_override(tmp_path):
    """A caller-provided 'seed' override must not collapse all candidates
    onto the same seed — per-candidate seeds always win."""
    mcp, workflow_manager, comfyui_client = _register_and_get_tool()
    fn = _get_registered_fn(mcp, "generate_candidates_tool")

    with patch("candidate_generator.requests.get") as mock_get:
        response = Mock()
        response.content = b"fake-bytes"
        response.raise_for_status = Mock()
        mock_get.return_value = response

        result = fn(
            workflow_id="pixel_art_style_lock",
            asset_name="task-plate",
            candidates_dir=str(tmp_path),
            overrides={"seed": 42, "prompt": "a cat"},
            count=3,
        )

    seeds = {c["seed"] for c in result["candidates"]}
    assert len(seeds) == 3  # not collapsed to a single seed=42
