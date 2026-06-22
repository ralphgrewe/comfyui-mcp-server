"""MCP tool for generating N raw candidates per asset (issue #30 / S2).

Wraps candidate_generator.generate_candidates() as a `generate_candidates`
MCP tool, reusing the same workflow loading/override path as run_workflow
so callers can pass the same overrides dict (prompt, palette_hex, seed
ignored/overridden per-candidate, etc.).
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

from mcp.server.fastmcp import FastMCP

from candidate_generator import (
    DEFAULT_CANDIDATE_COUNT,
    DEFAULT_SUB_BATCH_SIZE,
    generate_candidates,
)

logger = logging.getLogger("MCP_Server")


def register_candidate_tools(
    mcp: FastMCP,
    workflow_manager,
    comfyui_client,
    defaults_manager,
):
    """Register the generate_candidates MCP tool."""

    @mcp.tool()
    def generate_candidates_tool(
        workflow_id: str,
        asset_name: str,
        candidates_dir: str,
        overrides: Optional[Dict[str, Any]] = None,
        count: int = DEFAULT_CANDIDATE_COUNT,
        sub_batch_size: int = DEFAULT_SUB_BATCH_SIZE,
        seed: Optional[int] = None,
    ) -> dict:
        """Generate N raw candidates for one asset, each with a distinct seed.

        Replaces one-shot generation with a small loop of sub-batch
        ComfyUI submissions (never a single EmptyLatentImage with
        batch_size == count, to avoid GPU OOM at typical pixel-art
        resolutions). Each candidate's KSampler seed is distinct and
        recorded. The raw (pre-styling) PNG written by the workflow's
        raw SaveImage node (filename_prefix="ComfyUI-raw", from S1/#29)
        is copied into `candidates_dir/asset_name/`, alongside a
        `index.json` mapping seed -> raw file path.

        This tool deliberately does NOT select a "best" candidate
        (out of scope — see S4/S6) and does NOT touch the asset
        manifest (out of scope — see S5). The actual raw files in
        candidates_dir are the source of truth; byte-identical regen
        from a recorded seed is not guaranteed.

        Args:
            workflow_id: Workflow to run (must contain a KSampler and the
                S1 raw-output SaveImage branch, e.g. "pixel_art_style_lock").
            asset_name: Logical asset name, used as the subdirectory under
                candidates_dir (e.g. "task-plate").
            candidates_dir: Path to the scratch candidates root directory
                (e.g. "games/unicorn-math/design/candidates"). Created if
                missing. Caller is responsible for this living in a
                gitignored location.
            overrides: Workflow parameter overrides (prompt, palette_hex,
                lora_name, etc.) applied identically to every candidate.
                Any "seed" override is ignored — seeds are generated
                per-candidate by this tool.
            count: Number of candidates to generate (default 10).
            sub_batch_size: Max EmptyLatentImage batch_size per ComfyUI
                submission (default 1, a tuning knob — kept small to avoid
                GPU OOM; batch_size=count in one submission is never used).
            seed: Optional base seed for deterministic-but-distinct seed
                derivation across candidates. None = fully random seeds.

        Returns:
            dict with asset_name, candidates_dir, index_path, counts of
            succeeded/failed candidates, and a list of per-candidate
            seed/path/status info.
        """
        if overrides is None:
            overrides = {}
        # Per-candidate seeds are assigned by generate_candidates(); drop any
        # caller-provided seed override so it can't silently win.
        overrides = {k: v for k, v in overrides.items() if k != "seed"}

        workflow = workflow_manager.load_workflow(workflow_id)
        if not workflow:
            return {"error": f"Workflow '{workflow_id}' not found"}

        try:
            workflow = workflow_manager.apply_workflow_overrides(
                workflow, workflow_id, overrides, defaults_manager
            )
            workflow.pop("__override_report__", None)

            result = generate_candidates(
                comfyui_client=comfyui_client,
                workflow_template=workflow,
                asset_name=asset_name,
                candidates_root=Path(candidates_dir),
                count=count,
                sub_batch_size=sub_batch_size,
                seed=seed,
            )
            return result.to_dict()
        except Exception as exc:
            logger.exception("generate_candidates failed for asset '%s'", asset_name)
            return {"error": str(exc)}
