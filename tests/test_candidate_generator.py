"""Tests for candidate_generator.generate_candidates (issue #30 / S2).

Mocks the ComfyUI HTTP layer (comfyui_client.run_custom_workflow and the
/view fetch via requests.get) rather than requiring a live server, per
existing test conventions in this suite (see test_job_tools.py).
"""

import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from candidate_generator import (
    DEFAULT_CANDIDATE_COUNT,
    DEFAULT_SUB_BATCH_SIZE,
    RAW_FILENAME_PREFIX,
    _cap_batch_size,
    _distinct_seeds,
    _find_raw_asset,
    _set_seed,
    generate_candidates,
)


def _sample_workflow():
    """Minimal workflow with EmptyLatentImage, KSampler, and the S1 raw SaveImage."""
    return {
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 512, "batch_size": 1}},
        "6": {"class_type": "KSampler", "inputs": {"seed": 0, "steps": 20}},
        "7": {"class_type": "VAEDecode", "inputs": {}},
        "8": {"class_type": "SaveImage", "inputs": {"filename_prefix": "ComfyUI", "images": ["18", 0]}},
        "19": {"class_type": "SaveImage", "inputs": {"filename_prefix": RAW_FILENAME_PREFIX, "images": ["7", 0]}},
    }


def _outputs_for(seed: int, prompt_id: str):
    """Fake ComfyUI /history outputs dict: raw branch (node 19) + styled (node 8)."""
    return {
        "19": {"images": [{"filename": f"ComfyUI-raw_{prompt_id}_{seed}_.png", "subfolder": "", "type": "output"}]},
        "8": {"images": [{"filename": f"ComfyUI_{prompt_id}_{seed}_.png", "subfolder": "", "type": "output"}]},
    }


def _make_mock_client(seeds_seen=None):
    """Mock ComfyUIClient whose run_custom_workflow echoes back the seed it was given."""
    client = Mock()
    client.base_url = "http://localhost:8188"

    def _run_custom_workflow(workflow, preferred_output_keys=None, max_attempts=30):
        seed = None
        for node in workflow.values():
            if node.get("class_type") == "KSampler":
                seed = node["inputs"]["seed"]
        if seeds_seen is not None:
            seeds_seen.append(seed)
        prompt_id = f"prompt-{seed}"
        outputs = _outputs_for(seed, prompt_id)
        return {
            "asset_url": "http://localhost:8188/view?filename=x",
            "filename": outputs["8"]["images"][0]["filename"],
            "subfolder": "",
            "folder_type": "output",
            "prompt_id": prompt_id,
            "raw_outputs": outputs,
            "asset_metadata": {},
            "comfy_history": {},
            "submitted_workflow": workflow,
        }

    client.run_custom_workflow.side_effect = _run_custom_workflow
    return client


@pytest.fixture
def mock_requests_get():
    with patch("candidate_generator.requests.get") as mock_get:
        response = Mock()
        response.content = b"fake-png-bytes"
        response.raise_for_status = Mock()
        mock_get.return_value = response
        yield mock_get


def test_distinct_seeds_are_unique_and_correct_count():
    seeds = _distinct_seeds(10)
    assert len(seeds) == 10
    assert len(set(seeds)) == 10
    assert all(0 <= s < 2**32 for s in seeds)


def test_set_seed_updates_all_ksampler_nodes():
    workflow = _sample_workflow()
    _set_seed(workflow, 12345)
    assert workflow["6"]["inputs"]["seed"] == 12345


def test_cap_batch_size_never_exceeds_sub_batch_size():
    workflow = _sample_workflow()
    workflow["5"]["inputs"]["batch_size"] = 1
    _cap_batch_size(workflow, sub_batch_size=4)
    # Original batch_size (1) is already <= cap, so it stays 1 — never
    # raised to N candidates in a single EmptyLatentImage.
    assert workflow["5"]["inputs"]["batch_size"] == 1


def test_cap_batch_size_clamps_down_if_larger_than_cap():
    workflow = _sample_workflow()
    workflow["5"]["inputs"]["batch_size"] = 10
    _cap_batch_size(workflow, sub_batch_size=2)
    assert workflow["5"]["inputs"]["batch_size"] == 2


def test_find_raw_asset_selects_by_filename_prefix_not_first_in_dict():
    """Regression for the S1 'first matched asset' pitfall: even when the
    styled-final node (8) appears first in the outputs dict, the raw asset
    (node 19, prefix ComfyUI-raw) must still be the one selected."""
    workflow = _sample_workflow()
    outputs = {
        "8": {"images": [{"filename": "styled.png", "subfolder": "", "type": "output"}]},
        "19": {"images": [{"filename": "raw.png", "subfolder": "", "type": "output"}]},
    }
    raw_asset = _find_raw_asset(outputs, workflow)
    assert raw_asset is not None
    assert raw_asset["filename"] == "raw.png"


def test_find_raw_asset_returns_none_when_no_raw_node_present():
    workflow = {"8": {"class_type": "SaveImage", "inputs": {"filename_prefix": "ComfyUI", "images": ["18", 0]}}}
    outputs = {"8": {"images": [{"filename": "styled.png", "subfolder": "", "type": "output"}]}}
    assert _find_raw_asset(outputs, workflow) is None


def test_generate_candidates_default_count_is_ten():
    assert DEFAULT_CANDIDATE_COUNT == 10


def test_generate_candidates_produces_n_candidates_with_distinct_seeds(tmp_path, mock_requests_get):
    seeds_seen = []
    client = _make_mock_client(seeds_seen)
    workflow = _sample_workflow()

    result = generate_candidates(
        comfyui_client=client,
        workflow_template=workflow,
        asset_name="task-plate",
        candidates_root=tmp_path,
        count=5,
    )

    assert len(result.candidates) == 5
    assert len(result.succeeded) == 5
    assert len(result.failed) == 0
    assert len(set(c.seed for c in result.candidates)) == 5  # distinct seeds
    assert len(set(seeds_seen)) == 5  # workflow actually received distinct seeds


def test_generate_candidates_never_sets_batch_size_to_n(tmp_path, mock_requests_get):
    """OOM-avoidance: EmptyLatentImage batch_size must never be set to N
    candidates in a single submission — each submission stays capped at
    sub_batch_size (default 1)."""
    batch_sizes_seen = []
    client = Mock()
    client.base_url = "http://localhost:8188"

    def _run_custom_workflow(workflow, preferred_output_keys=None, max_attempts=30):
        batch_sizes_seen.append(workflow["5"]["inputs"]["batch_size"])
        seed = workflow["6"]["inputs"]["seed"]
        prompt_id = f"prompt-{seed}"
        return {
            "filename": f"ComfyUI_{seed}.png",
            "subfolder": "",
            "folder_type": "output",
            "prompt_id": prompt_id,
            "raw_outputs": _outputs_for(seed, prompt_id),
            "submitted_workflow": workflow,
        }

    client.run_custom_workflow.side_effect = _run_custom_workflow

    generate_candidates(
        comfyui_client=client,
        workflow_template=_sample_workflow(),
        asset_name="task-plate",
        candidates_root=tmp_path,
        count=10,  # the OOM-risk default N
        sub_batch_size=DEFAULT_SUB_BATCH_SIZE,
    )

    assert len(batch_sizes_seen) == 10
    assert all(b <= DEFAULT_SUB_BATCH_SIZE for b in batch_sizes_seen)
    assert max(batch_sizes_seen) != 10  # never batch_size == N in one go


def test_generate_candidates_writes_index_json_with_seed_to_path_mapping(tmp_path, mock_requests_get):
    client = _make_mock_client()
    result = generate_candidates(
        comfyui_client=client,
        workflow_template=_sample_workflow(),
        asset_name="task-plate",
        candidates_root=tmp_path,
        count=3,
    )

    index_path = tmp_path / "task-plate" / "index.json"
    assert index_path == result.index_path
    assert index_path.exists()

    index_data = json.loads(index_path.read_text())
    assert index_data["asset_name"] == "task-plate"
    assert len(index_data["candidates"]) == 3
    for entry, candidate in zip(index_data["candidates"], result.candidates):
        assert entry["seed"] == candidate.seed
        assert entry["raw_path"] == str(candidate.raw_path)
        assert entry["success"] is True


def test_generate_candidates_persists_raw_files_in_scratch_dir(tmp_path, mock_requests_get):
    client = _make_mock_client()
    result = generate_candidates(
        comfyui_client=client,
        workflow_template=_sample_workflow(),
        asset_name="task-plate",
        candidates_root=tmp_path,
        count=4,
    )

    asset_dir = tmp_path / "task-plate"
    raw_files = list(asset_dir.glob("*.png"))
    assert len(raw_files) == 4
    for candidate in result.candidates:
        assert candidate.raw_path.exists()
        assert candidate.raw_path.read_bytes() == b"fake-png-bytes"


def test_generate_candidates_records_failure_without_aborting_batch(tmp_path, mock_requests_get):
    """If one candidate's submission fails, the rest should still run and
    the failure should be recorded rather than raised."""
    client = Mock()
    client.base_url = "http://localhost:8188"
    call_count = {"n": 0}

    def _run_custom_workflow(workflow, preferred_output_keys=None, max_attempts=30):
        call_count["n"] += 1
        if call_count["n"] == 2:
            raise Exception("simulated ComfyUI failure")
        seed = workflow["6"]["inputs"]["seed"]
        prompt_id = f"prompt-{seed}"
        return {
            "filename": f"ComfyUI_{seed}.png",
            "subfolder": "",
            "folder_type": "output",
            "prompt_id": prompt_id,
            "raw_outputs": _outputs_for(seed, prompt_id),
            "submitted_workflow": workflow,
        }

    client.run_custom_workflow.side_effect = _run_custom_workflow

    result = generate_candidates(
        comfyui_client=client,
        workflow_template=_sample_workflow(),
        asset_name="task-plate",
        candidates_root=tmp_path,
        count=3,
    )

    assert len(result.candidates) == 3
    assert len(result.succeeded) == 2
    assert len(result.failed) == 1
    assert "simulated ComfyUI failure" in result.failed[0].error


def test_generate_candidates_rejects_invalid_count(tmp_path):
    client = _make_mock_client()
    with pytest.raises(ValueError):
        generate_candidates(
            comfyui_client=client,
            workflow_template=_sample_workflow(),
            asset_name="task-plate",
            candidates_root=tmp_path,
            count=0,
        )


def test_generate_candidates_rejects_invalid_sub_batch_size(tmp_path):
    client = _make_mock_client()
    with pytest.raises(ValueError):
        generate_candidates(
            comfyui_client=client,
            workflow_template=_sample_workflow(),
            asset_name="task-plate",
            candidates_root=tmp_path,
            count=2,
            sub_batch_size=0,
        )
