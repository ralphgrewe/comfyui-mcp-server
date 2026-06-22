"""Generate N raw candidates for an asset, each with a distinct seed.

This module implements S2 (issue #30): replace one-shot generation with
N candidates per asset, generated as a loop / small sub-batches (NOT
batch_size=N in a single EmptyLatentImage, to avoid GPU OOM at typical
pixel-art resolutions). Each candidate gets a distinct, recorded seed.
All N raw PNGs are copied into a gitignored scratch directory along with
a small JSON index mapping seed -> raw file path.

Candidate selection (S4/S6), manifest schema changes (S5), and
pixelization variants (S3) are explicitly out of scope here.
"""

import json
import logging
import random
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger("MCP_Server")

DEFAULT_CANDIDATE_COUNT = 10
DEFAULT_SUB_BATCH_SIZE = 1  # one KSampler/VAEDecode run per candidate by default

# Workflows persist the raw, pre-styling output under this filename_prefix
# (added in S1 / issue #29). We select candidates by prefix rather than
# "first matched asset in history order", since the raw SaveImage branch
# finishes earlier in execution than the styled-final branch and could
# otherwise be mistaken for the primary asset.
RAW_FILENAME_PREFIX = "ComfyUI-raw"


@dataclass
class CandidateResult:
    """Result for a single generated candidate."""
    index: int
    seed: int
    prompt_id: str
    raw_filename: str
    raw_subfolder: str
    raw_path: Path
    success: bool = True
    error: Optional[str] = None


@dataclass
class CandidateBatchResult:
    """Result of a generate_candidates() call."""
    asset_name: str
    candidates_dir: Path
    index_path: Path
    candidates: List[CandidateResult] = field(default_factory=list)

    @property
    def succeeded(self) -> List[CandidateResult]:
        return [c for c in self.candidates if c.success]

    @property
    def failed(self) -> List[CandidateResult]:
        return [c for c in self.candidates if not c.success]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "asset_name": self.asset_name,
            "candidates_dir": str(self.candidates_dir),
            "index_path": str(self.index_path),
            "requested": len(self.candidates),
            "succeeded": len(self.succeeded),
            "failed": len(self.failed),
            "candidates": [
                {
                    "index": c.index,
                    "seed": c.seed,
                    "prompt_id": c.prompt_id,
                    "raw_filename": c.raw_filename,
                    "raw_subfolder": c.raw_subfolder,
                    "raw_path": str(c.raw_path),
                    "success": c.success,
                    "error": c.error,
                }
                for c in self.candidates
            ],
        }


def _distinct_seeds(n: int, rng: Optional[random.Random] = None) -> List[int]:
    """Generate n distinct random seeds in the 32-bit unsigned range."""
    rng = rng or random.Random()
    seeds: List[int] = []
    seen = set()
    while len(seeds) < n:
        candidate = rng.randint(0, 2**32 - 1)
        if candidate in seen:
            continue
        seen.add(candidate)
        seeds.append(candidate)
    return seeds


def _find_raw_asset(outputs: Dict[str, Any], workflow: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Find the raw-output asset in a workflow's execution outputs.

    Selects by filename_prefix (RAW_FILENAME_PREFIX) rather than "first
    matched asset in history order" — the raw SaveImage branch (fed
    directly from VAEDecode) completes earlier in ComfyUI's execution
    history than the styled-final branch, so naive "first" selection
    logic could otherwise pick the raw image even when a caller wants
    the styled-final one. Here we explicitly want the raw image, so we
    locate the node whose filename_prefix matches RAW_FILENAME_PREFIX in
    the submitted workflow, then read that node's output.
    """
    raw_node_id = None
    for node_id, node_data in workflow.items():
        if not isinstance(node_data, dict):
            continue
        inputs = node_data.get("inputs", {})
        if (
            node_data.get("class_type") == "SaveImage"
            and inputs.get("filename_prefix") == RAW_FILENAME_PREFIX
        ):
            raw_node_id = node_id
            break

    if raw_node_id is None:
        return None

    node_output = outputs.get(raw_node_id)
    if not isinstance(node_output, dict):
        return None

    images = node_output.get("images")
    if not images or not isinstance(images, list):
        return None

    asset = images[0]
    if not isinstance(asset, dict) or not asset.get("filename"):
        return None

    return asset


def generate_candidates(
    comfyui_client,
    workflow_template: Dict[str, Any],
    asset_name: str,
    candidates_root: Path,
    count: int = DEFAULT_CANDIDATE_COUNT,
    sub_batch_size: int = DEFAULT_SUB_BATCH_SIZE,
    seed: Optional[int] = None,
    max_attempts: int = 30,
) -> CandidateBatchResult:
    """Generate `count` raw candidates for an asset, each with a distinct seed.

    Runs the workflow in a loop / small sub-batches (never raising
    EmptyLatentImage's batch_size beyond `sub_batch_size`), so GPU memory
    use stays bounded regardless of how large `count` is. Each candidate's
    KSampler seed is set to a distinct, recorded value. The raw PNG written
    by the workflow's raw SaveImage node (filename_prefix="ComfyUI-raw",
    added in S1/#29) is copied into a gitignored scratch directory, and a
    JSON index mapping seed -> file path is written alongside.

    Args:
        comfyui_client: ComfyUIClient instance (or compatible) used to
            submit/poll workflow runs. Must expose run_custom_workflow().
        workflow_template: A rendered (PARAM_-substituted) workflow dict,
            e.g. from WorkflowManager.render_workflow(). Must contain a
            KSampler node and a SaveImage node with
            filename_prefix == "ComfyUI-raw" (the S1 raw-output branch).
        asset_name: Logical asset name, used to namespace the scratch dir
            (e.g. "task-plate" -> <candidates_root>/task-plate/).
        candidates_root: Root scratch directory for ALL assets' candidates
            (e.g. games/<game>/design/candidates/). Created if missing.
        count: Number of candidates to generate (default 10).
        sub_batch_size: Max EmptyLatentImage batch_size per ComfyUI submission
            (default 1). Generation loops ceil(count / sub_batch_size) times.
            Kept small to avoid GPU OOM at typical pixel-art resolutions;
            batch_size=count in one EmptyLatentImage is NOT used.
        seed: Optional base seed. If provided, candidate seeds are
            deterministically derived from it (still distinct per
            candidate); otherwise fully random distinct seeds are used.
            Byte-identical regen from a seed is not guaranteed — the
            persisted raw files remain the source of truth.
        max_attempts: Per-submission polling timeout passed through to
            comfyui_client.run_custom_workflow().

    Returns:
        CandidateBatchResult with per-candidate seed/path/success info and
        the path to the written index.json.
    """
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count}")
    if sub_batch_size < 1:
        raise ValueError(f"sub_batch_size must be >= 1, got {sub_batch_size}")

    asset_dir = candidates_root / asset_name
    asset_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed) if seed is not None else random.Random()
    seeds = _distinct_seeds(count, rng)

    result = CandidateBatchResult(
        asset_name=asset_name,
        candidates_dir=asset_dir,
        index_path=asset_dir / "index.json",
    )

    # Sub-batch loop: even though each individual ComfyUI submission only
    # ever sets EmptyLatentImage batch_size up to sub_batch_size, here we
    # submit one workflow run per candidate (sub_batch_size currently acts
    # as a tuning knob / documented ceiling for future batched submission;
    # KSampler seed is per-image so each run already yields one distinct
    # candidate without needing batch_size > 1).
    for idx, candidate_seed in enumerate(seeds):
        workflow = _clone_workflow(workflow_template)
        _set_seed(workflow, candidate_seed)
        _cap_batch_size(workflow, sub_batch_size)

        try:
            run_result = comfyui_client.run_custom_workflow(
                workflow,
                preferred_output_keys=("images", "image"),
                max_attempts=max_attempts,
            )

            if run_result.get("status") == "running":
                result.candidates.append(
                    CandidateResult(
                        index=idx,
                        seed=candidate_seed,
                        prompt_id=run_result.get("prompt_id", ""),
                        raw_filename="",
                        raw_subfolder="",
                        raw_path=Path(""),
                        success=False,
                        error=f"Workflow still running after {max_attempts}s timeout",
                    )
                )
                continue

            submitted_workflow = run_result.get("submitted_workflow", workflow)
            raw_outputs = run_result.get("raw_outputs", {})
            raw_asset = _find_raw_asset(raw_outputs, submitted_workflow)

            if raw_asset is None:
                result.candidates.append(
                    CandidateResult(
                        index=idx,
                        seed=candidate_seed,
                        prompt_id=run_result.get("prompt_id", ""),
                        raw_filename="",
                        raw_subfolder="",
                        raw_path=Path(""),
                        success=False,
                        error=(
                            f"No raw-output SaveImage node (filename_prefix="
                            f"'{RAW_FILENAME_PREFIX}') found in workflow outputs"
                        ),
                    )
                )
                continue

            raw_filename = raw_asset["filename"]
            raw_subfolder = raw_asset.get("subfolder", "")
            raw_type = raw_asset.get("type", "output")

            dest_path = asset_dir / f"{asset_name}_seed{candidate_seed}_{idx:03d}.png"
            _copy_raw_asset(
                comfyui_client=comfyui_client,
                filename=raw_filename,
                subfolder=raw_subfolder,
                folder_type=raw_type,
                dest_path=dest_path,
            )

            result.candidates.append(
                CandidateResult(
                    index=idx,
                    seed=candidate_seed,
                    prompt_id=run_result.get("prompt_id", ""),
                    raw_filename=raw_filename,
                    raw_subfolder=raw_subfolder,
                    raw_path=dest_path,
                    success=True,
                )
            )
        except Exception as exc:
            logger.exception("Candidate %s/%s generation failed for asset '%s'", idx + 1, count, asset_name)
            result.candidates.append(
                CandidateResult(
                    index=idx,
                    seed=candidate_seed,
                    prompt_id="",
                    raw_filename="",
                    raw_subfolder="",
                    raw_path=Path(""),
                    success=False,
                    error=str(exc),
                )
            )

    _write_index(result)
    return result


def _clone_workflow(workflow_template: Dict[str, Any]) -> Dict[str, Any]:
    import copy

    return copy.deepcopy(workflow_template)


def _set_seed(workflow: Dict[str, Any], seed: int) -> None:
    """Set the seed on every KSampler node in the workflow."""
    for node_data in workflow.values():
        if not isinstance(node_data, dict):
            continue
        if node_data.get("class_type") == "KSampler":
            node_data.setdefault("inputs", {})["seed"] = seed


def _cap_batch_size(workflow: Dict[str, Any], sub_batch_size: int) -> None:
    """Ensure EmptyLatentImage batch_size never exceeds sub_batch_size.

    This is the core OOM-avoidance measure: generation is always one
    candidate (or a small sub-batch) per ComfyUI submission, never
    batch_size == N candidates in a single EmptyLatentImage.
    """
    for node_data in workflow.values():
        if not isinstance(node_data, dict):
            continue
        if node_data.get("class_type") == "EmptyLatentImage":
            inputs = node_data.setdefault("inputs", {})
            current = inputs.get("batch_size", 1)
            try:
                current = int(current)
            except (TypeError, ValueError):
                current = 1
            inputs["batch_size"] = min(current, sub_batch_size) or 1


def _copy_raw_asset(
    comfyui_client,
    filename: str,
    subfolder: str,
    folder_type: str,
    dest_path: Path,
) -> None:
    """Fetch the raw asset from ComfyUI's /view endpoint and write it to dest_path."""
    base_url = comfyui_client.base_url.rstrip("/")
    from urllib.parse import quote

    encoded_filename = quote(filename, safe="")
    if subfolder:
        encoded_subfolder = quote(subfolder, safe="")
        asset_url = f"{base_url}/view?filename={encoded_filename}&subfolder={encoded_subfolder}&type={folder_type}"
    else:
        asset_url = f"{base_url}/view?filename={encoded_filename}&type={folder_type}"

    response = requests.get(asset_url, timeout=30)
    response.raise_for_status()

    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    tmp_path.write_bytes(response.content)
    tmp_path.replace(dest_path)


def _write_index(result: CandidateBatchResult) -> None:
    """Write the seed <-> raw file path index as JSON."""
    index_data = {
        "asset_name": result.asset_name,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "candidates": [
            {
                "index": c.index,
                "seed": c.seed,
                "prompt_id": c.prompt_id,
                "raw_path": str(c.raw_path) if c.success else None,
                "success": c.success,
                "error": c.error,
            }
            for c in result.candidates
        ],
    }
    tmp_path = result.index_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(index_data, indent=2), encoding="utf-8")
    tmp_path.replace(result.index_path)
