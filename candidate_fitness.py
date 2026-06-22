"""Rank raw candidates (S2/#30) and recommend one, per S4 (issue #32).

Two-stage pipeline:

1. **Numeric pre-filter** (no vision call, near-zero cost): discards obvious
   losers before any vision pass using cheap pixel statistics —
   off-palette distance, near-blank/near-uniform frames, and color-histogram
   outliers. See `numeric_prefilter()`.
2. **Vision scoring** of the survivors against a rubric derived from the
   art bible's "Consistency rules" (`games/<game>/design/art-bible.md`,
   rules 1/2/4/5/6 — see `DEFAULT_RUBRIC` below): isolated subject, no
   scenery/horizon, correct subject identity, on-style. Vision scoring is
   a **pluggable interface** (`VisionScorer`) — see the module docstring
   on `default_vision_scorer` for why no live LLM call is made here.

`evaluate_candidates()` orchestrates both stages and emits a
machine-readable ranked result (a JSON-serializable dict), optionally
written to a `fitness.json` file alongside the candidate set — mirroring
`candidate_generator.py`'s and `pixelization.py`'s `index.json` convention.

Evaluation always runs against the **raw** candidate images (S2's raw
SaveImage branch output), per the issue: palette consistency is enforced
downstream (palette_lock) regardless of what this module finds, so a
candidate is judged here on subject/silhouette/composition, with the
off-palette *distance* used only as a fast, pre-vision smell test (large
deviation from the eventual palette-locked look correlates with a bad
candidate even before it's snapped).
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

from PIL import Image

logger = logging.getLogger("MCP_Server")

# ---------------------------------------------------------------------------
# Rubric
# ---------------------------------------------------------------------------

# Derived directly from games/unicorn-math/design/art-bible.md "Consistency
# rules" (rules 1, 2, 4, 5, 6) — isolated subject / no scenery-horizon /
# correct subject identity / on-style — which is itself the same bullet
# list issue #32 names. Kept generic (game-agnostic wording) so any game's
# art bible can reuse it; callers may pass a customized rubric instead.
DEFAULT_RUBRIC: Tuple[Dict[str, str], ...] = (
    {
        "id": "isolated_subject",
        "criterion": "Isolated subject, plain solid-color background",
        "detail": (
            "The asset is a single centered subject (or, for panel/frame "
            "assets, a horizontal decorative strip) on a plain background — "
            "no busy scene, no multiple subjects. Art bible rule 2/6."
        ),
    },
    {
        "id": "no_scenery_horizon",
        "criterion": "No scenery, horizon, or ground plane",
        "detail": (
            "No background scenery, horizon line, ground plane, or "
            "environment props bleed into the result — the asset must "
            "composite over the game's own background at runtime. "
            "Art bible rule 2."
        ),
    },
    {
        "id": "subject_identity",
        "criterion": "Correct subject identity",
        "detail": (
            "The generated subject matches what the prompt asked for "
            "(e.g. a unicorn, not an unrelated creature or object), with "
            "anatomy/silhouette that reads correctly at a glance."
        ),
    },
    {
        "id": "on_style",
        "criterion": "On-style: flat retro pixel-art rendering",
        "detail": (
            "Chunky, flat colors; no gradients, no soft anti-aliasing, no "
            "photographic/3D-render qualities. Art bible rule 1/4 (shared "
            "style suffix + negative-prompt convention)."
        ),
    },
)


# ---------------------------------------------------------------------------
# Stage 1: numeric pre-filter
# ---------------------------------------------------------------------------


@dataclass
class PrefilterResult:
    """Numeric pre-filter outcome for one candidate."""

    path: Path
    passed: bool
    off_palette_avg_distance: Optional[float] = None
    off_palette_max_distance: Optional[float] = None
    pixel_variance: Optional[float] = None
    histogram_outlier_score: Optional[float] = None
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": str(self.path),
            "passed": self.passed,
            "off_palette_avg_distance": self.off_palette_avg_distance,
            "off_palette_max_distance": self.off_palette_max_distance,
            "pixel_variance": self.pixel_variance,
            "histogram_outlier_score": self.histogram_outlier_score,
            "reasons": self.reasons,
        }


# Defaults are deliberately conservative (rarely false-positive on a
# legitimate candidate) — the pre-filter's job is to catch *obvious*
# losers cheaply, not to make borderline calls a human/vision pass should
# make instead.
DEFAULT_BLANK_VARIANCE_THRESHOLD = 25.0
DEFAULT_OFF_PALETTE_AVG_THRESHOLD = 140.0
# histogram_outlier_score is a normalized L1 ("total variation") distance
# between two probability distributions, bounded to [0, 2] (0 = identical,
# 2 = disjoint support). 0.9 flags a candidate whose color distribution
# shares very little mass with its siblings' average.
DEFAULT_HISTOGRAM_OUTLIER_THRESHOLD = 0.9


def _parse_palette(palette_hex: str) -> List[Tuple[int, int, int]]:
    from comfyui_nodes.palette_lock import _parse_palette_hex

    return _parse_palette_hex(palette_hex)


def _nearest_palette_distance(pixel: Tuple[int, int, int], colors: Sequence[Tuple[int, int, int]]) -> float:
    best = None
    for color in colors:
        dist = ((pixel[0] - color[0]) ** 2 + (pixel[1] - color[1]) ** 2 + (pixel[2] - color[2]) ** 2) ** 0.5
        if best is None or dist < best:
            best = dist
    return best if best is not None else 0.0


def _off_palette_distances(image: Image.Image, colors: Sequence[Tuple[int, int, int]]) -> Tuple[float, float]:
    """Return (avg, max) per-pixel distance to the nearest palette color.

    Sampled over the full pixel grid (images here are small pixel-art
    canvases, so this is cheap — no need to downsample further).
    """
    rgb = image.convert("RGB")
    pixels = list(rgb.getdata())
    if not pixels:
        return 0.0, 0.0
    distances = [_nearest_palette_distance(p, colors) for p in pixels]
    return sum(distances) / len(distances), max(distances)


def _pixel_variance(image: Image.Image) -> float:
    """Average per-channel variance across the image — a cheap near-blank /
    near-uniform-frame detector (a flat-color or near-flat image has ~0
    variance regardless of which color it's flat in)."""
    rgb = image.convert("RGB")
    channels = rgb.split()
    total_variance = 0.0
    for channel in channels:
        histogram = channel.histogram()
        n = sum(histogram)
        if n == 0:
            continue
        mean = sum(i * count for i, count in enumerate(histogram)) / n
        variance = sum(((i - mean) ** 2) * count for i, count in enumerate(histogram)) / n
        total_variance += variance
    return total_variance / len(channels)


def _histogram_outlier_score(image: Image.Image, reference_histograms: Optional[List[List[int]]]) -> Optional[float]:
    """Normalized L1 ("total variation") distance between this image's color
    histogram and the average histogram of its sibling candidates (passed
    in by the caller as `reference_histograms`). Returns None if there's
    nothing to compare against yet (e.g. only one candidate, or caller
    didn't request it).

    Bounded to [0, 2] (0 = identical distributions, 2 = fully disjoint
    support) — unlike a chi-square-style distance, this stays well-behaved
    even when histogram buckets are sparse (typical for small/flat-color
    pixel-art images), so a single bucket with near-zero reference mass
    can't blow the score up arbitrarily.

    A high score means this candidate's color distribution shares little
    mass with its siblings' average — e.g. a generation that drifted onto
    a wildly different (often off-prompt or off-style) color composition
    while everything else in the batch landed on a similar look.
    """
    if not reference_histograms:
        return None

    rgb = image.convert("RGB")
    histogram = rgb.histogram()

    def _normalize(h: List[int]) -> List[float]:
        total = sum(h) or 1
        return [v / total for v in h]

    norm_self = _normalize(histogram)
    norm_refs = [_normalize(h) for h in reference_histograms]
    avg_ref = [sum(vals) / len(vals) for vals in zip(*norm_refs)]

    return sum(abs(self_val - ref_val) for self_val, ref_val in zip(norm_self, avg_ref))


def numeric_prefilter(
    paths: Sequence[Path],
    palette_hex: Optional[str] = None,
    blank_variance_threshold: float = DEFAULT_BLANK_VARIANCE_THRESHOLD,
    off_palette_avg_threshold: float = DEFAULT_OFF_PALETTE_AVG_THRESHOLD,
    histogram_outlier_threshold: float = DEFAULT_HISTOGRAM_OUTLIER_THRESHOLD,
) -> List[PrefilterResult]:
    """Run the cheap numeric pre-filter over a batch of raw candidate images.

    No vision call is made here — every check is plain pixel statistics,
    so this is fast enough to run over every candidate before any (costlier)
    vision scoring.

    Checks:
      - **Off-palette distance**: if `palette_hex` is given, the average
        per-pixel distance to the nearest art-bible palette color. A raw
        (pre-palette-lock) candidate is *expected* to deviate somewhat —
        the palette-lock pixel-snap step (S1/#23) is what enforces the
        palette downstream — but a candidate whose average distance is far
        beyond the rest of the batch signals a generation that drifted
        badly off the intended color story (e.g. wrong subject, wrong
        scene) rather than one that will simply snap cleanly.
      - **Near-blank / near-uniform frame**: average per-channel pixel
        variance below `blank_variance_threshold` flags a blank/near-flat
        image (a failed generation, e.g. all-black or all-white canvas).
      - **Color-histogram outlier**: a candidate whose color histogram is a
        strong outlier (normalized L1 distance) relative to the rest of the
        batch's average histogram is flagged — catches "wildly different
        composition" drift a single-image variance check would miss. Only
        evaluated when there are at least 3 candidates total (2+ siblings)
        — with fewer, "outlier relative to the batch" isn't a meaningful
        comparison.

    Args:
        paths: Raw candidate image paths (the S2 raw PNGs).
        palette_hex: Optional comma-separated #RRGGBB art-bible palette
            (e.g. from the asset manifest's `params.palette_hex`). If
            omitted, the off-palette check is skipped (its fields stay
            None) — the blank/histogram checks still run.
        blank_variance_threshold: Candidates with avg per-channel pixel
            variance below this are flagged as near-blank/near-uniform.
        off_palette_avg_threshold: Candidates with avg off-palette distance
            above this are flagged.
        histogram_outlier_threshold: Candidates with a histogram-outlier
            score above this (relative to the batch average) are flagged.

    Returns:
        One PrefilterResult per input path, each with `passed` plus the
        raw metrics and human-readable `reasons` for any failure.
    """
    colors = _parse_palette(palette_hex) if palette_hex else None

    images: List[Image.Image] = []
    for path in paths:
        with Image.open(path) as img:
            images.append(img.convert("RGB").copy())

    histograms = [img.histogram() for img in images]

    results: List[PrefilterResult] = []
    for path, image, histogram in zip(paths, images, histograms):
        reasons: List[str] = []

        variance = _pixel_variance(image)
        if variance < blank_variance_threshold:
            reasons.append(
                f"near-blank/near-uniform frame: pixel variance {variance:.2f} "
                f"< threshold {blank_variance_threshold}"
            )

        avg_dist: Optional[float] = None
        max_dist: Optional[float] = None
        if colors is not None:
            avg_dist, max_dist = _off_palette_distances(image, colors)
            if avg_dist > off_palette_avg_threshold:
                reasons.append(
                    f"off-palette: avg distance {avg_dist:.2f} > threshold "
                    f"{off_palette_avg_threshold}"
                )

        # Compare against the OTHER candidates' histograms (exclude self).
        # Requires at least 2 siblings (3+ candidates total) — with only one
        # sibling, "outlier vs. a single other image" is a meaningless,
        # always-symmetric comparison rather than a consensus-vs-outlier
        # signal, so the check is skipped for very small batches.
        sibling_histograms = [h for h in histograms if h is not histogram]
        outlier_score = (
            _histogram_outlier_score(image, sibling_histograms) if len(sibling_histograms) >= 2 else None
        )
        if outlier_score is not None and outlier_score > histogram_outlier_threshold:
            reasons.append(
                f"color-histogram outlier: score {outlier_score:.2f} > threshold "
                f"{histogram_outlier_threshold}"
            )

        results.append(
            PrefilterResult(
                path=Path(path),
                passed=not reasons,
                off_palette_avg_distance=avg_dist,
                off_palette_max_distance=max_dist,
                pixel_variance=variance,
                histogram_outlier_score=outlier_score,
                reasons=reasons,
            )
        )

    return results


# ---------------------------------------------------------------------------
# Stage 2: vision scoring (pluggable)
# ---------------------------------------------------------------------------


class VisionScorer(Protocol):
    """Callable interface for scoring one candidate image against a rubric.

    Implementations take an image path and the rubric (a sequence of
    {"id", "criterion", "detail"} dicts, see DEFAULT_RUBRIC) and return a
    dict shaped like::

        {
            "score": 0.0-1.0,            # overall on-style/consistency score
            "reasons": ["...", ...],      # short human-readable justifications
            "criteria": {                 # optional per-criterion breakdown
                "isolated_subject": {"pass": True, "reason": "..."},
                ...
            },
        }

    Only `score` (float) and `reasons` (list[str]) are required; `criteria`
    is optional but recommended so a human/GUI can see *why* a candidate
    scored the way it did.
    """

    def __call__(self, image_path: Path, rubric: Sequence[Dict[str, str]]) -> Dict[str, Any]:
        ...


def default_vision_scorer(image_path: Path, rubric: Sequence[Dict[str, str]] = DEFAULT_RUBRIC) -> Dict[str, Any]:
    """Reference (non-functional) VisionScorer implementation.

    This is intentionally a **stub that raises**, not a live integration:
    there is no Claude/Anthropic API key available in this codebase's test
    environment, and this module must stay fully unit-testable without
    network access or live LLM calls (see issue #32's scope note). Real
    vision scoring is expected to be wired up later by whatever caller has
    access to a vision-capable model — e.g.:

      - The `art-generator` Claude Code agent, which already has
        `view_image` available, calling it on `image_path` and asking the
        model to score each `rubric` criterion (the agent's own judgment
        call against the art bible's Consistency rules), or
      - A direct call to a vision-capable model API (e.g. the Anthropic
        Messages API with an image content block) from a context that has
        a live API key, parsing the response into this function's return
        shape.

    Callers that want real scoring must inject their own `VisionScorer`
    callable into `evaluate_candidates(vision_scorer=...)` rather than
    relying on this default. Tests in this repo always inject a fake/mock
    scorer — this function is never called in CI/pytest.

    Raises:
        NotImplementedError: always — this is a documentation stub, not a
            working implementation.
    """
    raise NotImplementedError(
        "default_vision_scorer is a documentation stub (see its docstring) — "
        "inject a real VisionScorer (e.g. one backed by the art-generator "
        "agent's view_image, or a direct vision-LLM API call) via "
        "evaluate_candidates(vision_scorer=...)."
    )


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


@dataclass
class CandidateScore:
    """Final per-candidate evaluation result."""

    path: Path
    seed: Optional[int]
    prefilter: PrefilterResult
    vision_score: Optional[float] = None
    vision_reasons: List[str] = field(default_factory=list)
    vision_criteria: Optional[Dict[str, Any]] = None
    vision_skipped_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": str(self.path),
            "seed": self.seed,
            "prefilter": self.prefilter.to_dict(),
            "vision_score": self.vision_score,
            "vision_reasons": self.vision_reasons,
            "vision_criteria": self.vision_criteria,
            "vision_skipped_reason": self.vision_skipped_reason,
        }


@dataclass
class EvaluationResult:
    """Result of evaluate_candidates(): ranking + recommended pick."""

    asset_name: Optional[str]
    rubric: Tuple[Dict[str, str], ...]
    scores: List[CandidateScore] = field(default_factory=list)
    ranking: List[int] = field(default_factory=list)  # indices into `scores`, best first
    recommended_index: Optional[int] = None

    @property
    def recommended(self) -> Optional[CandidateScore]:
        if self.recommended_index is None:
            return None
        return self.scores[self.recommended_index]

    def to_dict(self) -> Dict[str, Any]:
        recommended = self.recommended
        return {
            "asset_name": self.asset_name,
            "rubric": list(self.rubric),
            "candidates": [s.to_dict() for s in self.scores],
            "ranking": self.ranking,
            "recommended_index": self.recommended_index,
            "recommended_seed": recommended.seed if recommended else None,
            "recommended_path": str(recommended.path) if recommended else None,
        }

    def write(self, path: Path) -> Path:
        """Write this result as machine-readable JSON, e.g. fitness.json
        alongside the candidate set's index.json (atomic write, mirroring
        candidate_generator.py's/_write_index's convention)."""
        path = Path(path)
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        tmp_path.replace(path)
        return path


def _seed_for_path(path: Path, seeds_by_path: Optional[Dict[str, int]]) -> Optional[int]:
    if not seeds_by_path:
        return None
    return seeds_by_path.get(str(path))


def seeds_by_path_from_index(index_data: Dict[str, Any]) -> Dict[str, int]:
    """Build a {raw_path: seed} lookup from a generate_candidates() index.json
    dict (see candidate_generator._write_index), for convenience callers that
    have the index on hand but not a list of CandidateResult objects."""
    mapping: Dict[str, int] = {}
    for entry in index_data.get("candidates", []):
        if entry.get("success") and entry.get("raw_path"):
            mapping[entry["raw_path"]] = entry["seed"]
    return mapping


def evaluate_candidates(
    paths: Sequence[Path],
    vision_scorer: Callable[[Path, Sequence[Dict[str, str]]], Dict[str, Any]],
    palette_hex: Optional[str] = None,
    rubric: Sequence[Dict[str, str]] = DEFAULT_RUBRIC,
    seeds_by_path: Optional[Dict[str, int]] = None,
    asset_name: Optional[str] = None,
    blank_variance_threshold: float = DEFAULT_BLANK_VARIANCE_THRESHOLD,
    off_palette_avg_threshold: float = DEFAULT_OFF_PALETTE_AVG_THRESHOLD,
    histogram_outlier_threshold: float = DEFAULT_HISTOGRAM_OUTLIER_THRESHOLD,
) -> EvaluationResult:
    """Rank raw candidates and recommend one (S4 / issue #32).

    Pipeline:
      1. Run `numeric_prefilter()` over every candidate (no vision call).
      2. Vision-score only the survivors via the injected `vision_scorer`
         (a `VisionScorer`-shaped callable) — pre-filtered candidates never
         reach the vision scorer, keeping vision-call cost bounded to the
         candidates worth spending it on.
      3. Rank: survivors first (sorted by vision score, descending),
         pre-filtered-out candidates last (sorted by least-bad prefilter
         metrics, so the ranking is still total even when everything in a
         pathological batch got filtered). Recommend the top-ranked
         survivor; if none survived the pre-filter, no recommendation is
         made (`recommended_index` is None) — a fully pre-filtered batch
         means every candidate is a known loser and regeneration is the
         right call, not picking "the best of a bad batch."

    Args:
        paths: Raw candidate image paths (the S2 raw PNGs) — always
            evaluated as the raw, pre-pixelization image per the issue
            (pixelization-variant scoring is out of scope / can reuse this
            later).
        vision_scorer: A `VisionScorer`-shaped callable. Required — there is
            no live default (see `default_vision_scorer`'s docstring); test
            callers inject a fake/mock.
        palette_hex: Optional comma-separated #RRGGBB art-bible palette,
            passed through to `numeric_prefilter()`.
        rubric: Consistency-rule criteria passed to `vision_scorer` and
            recorded in the result. Defaults to `DEFAULT_RUBRIC`.
        seeds_by_path: Optional {str(path): seed} lookup (e.g. from
            `seeds_by_path_from_index()`) so the result's `recommended_seed`
            is populated.
        asset_name: Optional logical asset name, recorded in the result.
        blank_variance_threshold / off_palette_avg_threshold /
            histogram_outlier_threshold: Passed through to
            `numeric_prefilter()`.

    Returns:
        EvaluationResult with the full ranking, per-candidate scores, and
        the recommended pick.
    """
    paths = [Path(p) for p in paths]
    prefilter_results = numeric_prefilter(
        paths,
        palette_hex=palette_hex,
        blank_variance_threshold=blank_variance_threshold,
        off_palette_avg_threshold=off_palette_avg_threshold,
        histogram_outlier_threshold=histogram_outlier_threshold,
    )

    scores: List[CandidateScore] = []
    for prefilter_result in prefilter_results:
        seed = _seed_for_path(prefilter_result.path, seeds_by_path)
        candidate_score = CandidateScore(
            path=prefilter_result.path,
            seed=seed,
            prefilter=prefilter_result,
        )

        if prefilter_result.passed:
            try:
                vision_result = vision_scorer(prefilter_result.path, rubric)
                candidate_score.vision_score = float(vision_result.get("score", 0.0))
                candidate_score.vision_reasons = list(vision_result.get("reasons", []))
                candidate_score.vision_criteria = vision_result.get("criteria")
            except Exception as exc:
                logger.exception("Vision scoring failed for candidate %s", prefilter_result.path)
                candidate_score.vision_skipped_reason = f"vision scoring error: {exc}"
        else:
            candidate_score.vision_skipped_reason = "pre-filtered: " + "; ".join(prefilter_result.reasons)

        scores.append(candidate_score)

    ranking = _rank(scores)
    recommended_index = ranking[0] if ranking and scores[ranking[0]].vision_score is not None else None

    return EvaluationResult(
        asset_name=asset_name,
        rubric=tuple(rubric),
        scores=scores,
        ranking=ranking,
        recommended_index=recommended_index,
    )


def _rank(scores: List[CandidateScore]) -> List[int]:
    """Order candidate indices best-first.

    Survivors (vision_score is not None) sort first, by descending vision
    score. Pre-filtered candidates sort after, ordered by "least bad"
    (fewest prefilter reasons, then lowest off-palette distance) so the
    ranking stays total/deterministic even when nothing survived.
    """
    survivors = [i for i, s in enumerate(scores) if s.vision_score is not None]
    filtered_out = [i for i, s in enumerate(scores) if s.vision_score is None]

    survivors.sort(key=lambda i: scores[i].vision_score, reverse=True)
    filtered_out.sort(
        key=lambda i: (
            len(scores[i].prefilter.reasons),
            scores[i].prefilter.off_palette_avg_distance or 0.0,
        )
    )
    return survivors + filtered_out
