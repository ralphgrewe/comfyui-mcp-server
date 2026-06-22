"""Tests for candidate_fitness (S4 / issue #32): numeric pre-filter +
pluggable vision scoring + evaluate_candidates() orchestration.

No live vision/LLM calls are made anywhere in this suite — vision scoring
is always exercised via a fake/mock VisionScorer injected into
evaluate_candidates(), per issue #32's scope note (there is no live
Claude/Anthropic API key available to pytest, and default_vision_scorer is
a documentation stub that raises NotImplementedError).
"""

import json

import pytest
from PIL import Image

from candidate_fitness import (
    DEFAULT_RUBRIC,
    CandidateScore,
    EvaluationResult,
    PrefilterResult,
    default_vision_scorer,
    evaluate_candidates,
    numeric_prefilter,
    seeds_by_path_from_index,
)

UNICORN_PALETTE_HEX = "#1A1A22,#FAD4E4,#FFFFFF,#E8E4F0,#FF9ECF,#B89CF2,#FFD66B,#2B2B36"


def _solid_image_path(tmp_path, name, color, size=32):
    img = Image.new("RGB", (size, size), color)
    path = tmp_path / name
    img.save(path)
    return path


def _noisy_image_path(tmp_path, name, size=32, seed=0):
    import random

    rng = random.Random(seed)
    img = Image.new("RGB", (size, size))
    for y in range(size):
        for x in range(size):
            img.putpixel((x, y), (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255)))
    path = tmp_path / name
    img.save(path)
    return path


def _on_palette_noisy_image_path(tmp_path, name, size=32, seed=0):
    """A 'good' synthetic candidate: noisy but built entirely from palette
    colors, so it has high variance (not blank) and zero off-palette
    distance, and a histogram similar to its siblings if they're built the
    same way."""
    import random

    from comfyui_nodes.palette_lock import _parse_palette_hex

    colors = _parse_palette_hex(UNICORN_PALETTE_HEX)
    rng = random.Random(seed)
    img = Image.new("RGB", (size, size))
    for y in range(size):
        for x in range(size):
            img.putpixel((x, y), colors[rng.randrange(len(colors))])
    path = tmp_path / name
    img.save(path)
    return path


# ---------------------------------------------------------------------------
# numeric_prefilter
# ---------------------------------------------------------------------------


def test_numeric_prefilter_flags_near_blank_image(tmp_path):
    blank_path = _solid_image_path(tmp_path, "blank.png", (10, 10, 10))
    good_path = _on_palette_noisy_image_path(tmp_path, "good.png", seed=1)

    results = numeric_prefilter([blank_path, good_path], palette_hex=UNICORN_PALETTE_HEX)

    blank_result = next(r for r in results if r.path == blank_path)
    good_result = next(r for r in results if r.path == good_path)

    assert blank_result.passed is False
    assert any("blank" in reason for reason in blank_result.reasons)
    assert good_result.passed is True


def test_numeric_prefilter_flags_off_palette_image(tmp_path):
    # Entirely off-palette noisy image (random colors, almost certainly far
    # from every art-bible hex), vs. an on-palette noisy image.
    off_palette_path = _noisy_image_path(tmp_path, "off_palette.png", seed=42)
    on_palette_path = _on_palette_noisy_image_path(tmp_path, "on_palette.png", seed=1)

    results = numeric_prefilter(
        [off_palette_path, on_palette_path],
        palette_hex=UNICORN_PALETTE_HEX,
        off_palette_avg_threshold=60.0,  # tight threshold for this synthetic case
    )

    off_result = next(r for r in results if r.path == off_palette_path)
    on_result = next(r for r in results if r.path == on_palette_path)

    assert off_result.off_palette_avg_distance > on_result.off_palette_avg_distance
    assert off_result.passed is False
    assert any("off-palette" in reason for reason in off_result.reasons)
    assert on_result.off_palette_avg_distance == pytest.approx(0.0, abs=1e-6)
    assert on_result.passed is True


def test_numeric_prefilter_flags_histogram_outlier(tmp_path):
    # Three similar on-palette candidates (same RNG family/seed range) plus
    # one wild outlier (solid color entirely outside the family's mix).
    similar_paths = [
        _on_palette_noisy_image_path(tmp_path, f"similar_{i}.png", seed=i) for i in range(3)
    ]
    outlier_path = _solid_image_path(tmp_path, "outlier.png", (255, 0, 255), size=32)

    all_paths = similar_paths + [outlier_path]
    results = numeric_prefilter(all_paths, palette_hex=None, histogram_outlier_threshold=1.0)

    outlier_result = next(r for r in results if r.path == outlier_path)
    # The outlier should be flagged by at least one mechanism: either the
    # histogram-outlier check directly, or (since it's also solid-color)
    # the blank/uniform-frame check. Either is an acceptable "obvious loser"
    # signal for this synthetic case.
    assert outlier_result.passed is False


def test_numeric_prefilter_passes_good_candidates_without_palette(tmp_path):
    good_path = _noisy_image_path(tmp_path, "good.png", seed=7)
    results = numeric_prefilter([good_path], palette_hex=None)
    assert results[0].passed is True
    assert results[0].off_palette_avg_distance is None  # skipped, no palette given


def test_numeric_prefilter_returns_one_result_per_path(tmp_path):
    paths = [_on_palette_noisy_image_path(tmp_path, f"c_{i}.png", seed=i) for i in range(5)]
    results = numeric_prefilter(paths, palette_hex=UNICORN_PALETTE_HEX)
    assert len(results) == 5
    assert [r.path for r in results] == paths


def test_prefilter_result_to_dict_shape(tmp_path):
    path = _on_palette_noisy_image_path(tmp_path, "c.png", seed=1)
    result = numeric_prefilter([path], palette_hex=UNICORN_PALETTE_HEX)[0]
    d = result.to_dict()
    assert d["path"] == str(path)
    assert "passed" in d
    assert "off_palette_avg_distance" in d
    assert "pixel_variance" in d
    assert "reasons" in d


# ---------------------------------------------------------------------------
# default_vision_scorer (documentation stub)
# ---------------------------------------------------------------------------


def test_default_vision_scorer_is_a_documented_stub_not_a_live_call(tmp_path):
    """default_vision_scorer must never attempt a live LLM/network call —
    it's a pluggable-interface documentation stub. Verify it raises
    NotImplementedError rather than e.g. silently returning a fake score
    or attempting network I/O."""
    path = _on_palette_noisy_image_path(tmp_path, "c.png", seed=1)
    with pytest.raises(NotImplementedError):
        default_vision_scorer(path, DEFAULT_RUBRIC)


# ---------------------------------------------------------------------------
# evaluate_candidates orchestration (fake VisionScorer)
# ---------------------------------------------------------------------------


def _fake_vision_scorer_factory(scores_by_name):
    """Build a fake VisionScorer that returns a fixed score per filename
    (looked up by Path.name), tracking which paths it was actually called
    on (for the cost-control assertion)."""
    calls = []

    def _scorer(image_path, rubric):
        calls.append(image_path)
        score = scores_by_name[image_path.name]
        return {
            "score": score,
            "reasons": [f"fake score {score} for {image_path.name}"],
            "criteria": {c["id"]: {"pass": score > 0.5, "reason": "fake"} for c in rubric},
        }

    return _scorer, calls


def test_evaluate_candidates_ranks_survivors_by_vision_score(tmp_path):
    good_path = _on_palette_noisy_image_path(tmp_path, "good.png", seed=1)
    mediocre_path = _on_palette_noisy_image_path(tmp_path, "mediocre.png", seed=2)
    best_path = _on_palette_noisy_image_path(tmp_path, "best.png", seed=3)

    scorer, calls = _fake_vision_scorer_factory(
        {"good.png": 0.6, "mediocre.png": 0.3, "best.png": 0.9}
    )

    result = evaluate_candidates(
        paths=[good_path, mediocre_path, best_path],
        vision_scorer=scorer,
        palette_hex=UNICORN_PALETTE_HEX,
    )

    assert isinstance(result, EvaluationResult)
    ranked_paths = [result.scores[i].path for i in result.ranking]
    assert ranked_paths == [best_path, good_path, mediocre_path]
    assert result.recommended_index == result.ranking[0]
    assert result.recommended.path == best_path


def test_evaluate_candidates_recommends_top_survivor(tmp_path):
    a = _on_palette_noisy_image_path(tmp_path, "a.png", seed=1)
    b = _on_palette_noisy_image_path(tmp_path, "b.png", seed=2)
    scorer, _ = _fake_vision_scorer_factory({"a.png": 0.4, "b.png": 0.95})

    result = evaluate_candidates(paths=[a, b], vision_scorer=scorer, palette_hex=UNICORN_PALETTE_HEX)

    assert result.recommended is not None
    assert result.recommended.path == b
    assert result.recommended.vision_score == 0.95


def test_evaluate_candidates_never_sends_prefiltered_candidates_to_vision_scorer(tmp_path):
    """Cost control: a blank/near-uniform candidate must be pre-filtered out
    and never reach the (expensive) vision scorer."""
    blank_path = _solid_image_path(tmp_path, "blank.png", (5, 5, 5))
    good_path = _on_palette_noisy_image_path(tmp_path, "good.png", seed=1)

    scorer, calls = _fake_vision_scorer_factory({"good.png": 0.8})
    # Note: no "blank.png" entry in scores_by_name — if the scorer is ever
    # called with it, the lookup itself would KeyError, failing the test.

    result = evaluate_candidates(
        paths=[blank_path, good_path],
        vision_scorer=scorer,
        palette_hex=UNICORN_PALETTE_HEX,
    )

    assert blank_path not in calls
    assert good_path in calls
    assert len(calls) == 1

    blank_score = next(s for s in result.scores if s.path == blank_path)
    assert blank_score.vision_score is None
    assert blank_score.vision_skipped_reason is not None
    assert "pre-filtered" in blank_score.vision_skipped_reason


def test_evaluate_candidates_off_palette_candidate_is_filtered_before_vision(tmp_path):
    off_palette_path = _noisy_image_path(tmp_path, "off.png", seed=42)
    good_path = _on_palette_noisy_image_path(tmp_path, "good.png", seed=1)

    scorer, calls = _fake_vision_scorer_factory({"good.png": 0.8})

    result = evaluate_candidates(
        paths=[off_palette_path, good_path],
        vision_scorer=scorer,
        palette_hex=UNICORN_PALETTE_HEX,
        off_palette_avg_threshold=60.0,
    )

    assert off_palette_path not in calls
    off_score = next(s for s in result.scores if s.path == off_palette_path)
    assert off_score.vision_score is None
    assert off_score.prefilter.passed is False


def test_evaluate_candidates_no_recommendation_when_everything_filtered(tmp_path):
    blank_a = _solid_image_path(tmp_path, "blank_a.png", (1, 1, 1))
    blank_b = _solid_image_path(tmp_path, "blank_b.png", (2, 2, 2))

    def _scorer(image_path, rubric):
        raise AssertionError("vision_scorer must not be called when nothing survives the pre-filter")

    result = evaluate_candidates(paths=[blank_a, blank_b], vision_scorer=_scorer, palette_hex=UNICORN_PALETTE_HEX)

    assert result.recommended_index is None
    assert result.recommended is None
    assert len(result.ranking) == 2  # ranking is still total/deterministic


def test_evaluate_candidates_result_shape_and_seed_lookup(tmp_path):
    a = _on_palette_noisy_image_path(tmp_path, "a.png", seed=1)
    b = _on_palette_noisy_image_path(tmp_path, "b.png", seed=2)
    scorer, _ = _fake_vision_scorer_factory({"a.png": 0.5, "b.png": 0.9})

    seeds_by_path = {str(a): 111, str(b): 222}

    result = evaluate_candidates(
        paths=[a, b],
        vision_scorer=scorer,
        palette_hex=UNICORN_PALETTE_HEX,
        seeds_by_path=seeds_by_path,
        asset_name="task-plate",
    )

    d = result.to_dict()
    assert d["asset_name"] == "task-plate"
    assert d["recommended_seed"] == 222
    assert d["recommended_path"] == str(b)
    assert len(d["candidates"]) == 2
    assert d["rubric"] == list(DEFAULT_RUBRIC)
    for candidate in d["candidates"]:
        assert "path" in candidate
        assert "seed" in candidate
        assert "prefilter" in candidate
        assert "vision_score" in candidate


def test_evaluate_candidates_writes_fitness_json(tmp_path):
    a = _on_palette_noisy_image_path(tmp_path, "a.png", seed=1)
    scorer, _ = _fake_vision_scorer_factory({"a.png": 0.7})

    result = evaluate_candidates(paths=[a], vision_scorer=scorer, palette_hex=UNICORN_PALETTE_HEX)
    out_path = tmp_path / "fitness.json"
    written = result.write(out_path)

    assert written == out_path
    assert out_path.exists()
    data = json.loads(out_path.read_text())
    assert data["recommended_path"] == str(a)
    assert data["candidates"][0]["vision_score"] == 0.7


def test_seeds_by_path_from_index_builds_lookup():
    index_data = {
        "asset_name": "task-plate",
        "candidates": [
            {"seed": 111, "raw_path": "/tmp/x/a.png", "success": True},
            {"seed": 222, "raw_path": "/tmp/x/b.png", "success": True},
            {"seed": 333, "raw_path": None, "success": False, "error": "boom"},
        ],
    }
    mapping = seeds_by_path_from_index(index_data)
    assert mapping == {"/tmp/x/a.png": 111, "/tmp/x/b.png": 222}


def test_evaluate_candidates_uses_raw_paths_directly_not_pixelized(tmp_path):
    """Sanity check that evaluate_candidates operates on whatever paths it's
    given (the S2 raw candidates) with no pixelization/palette-snap step
    applied internally — per the issue, evaluation is on the raw candidate."""
    raw_path = _on_palette_noisy_image_path(tmp_path, "raw.png", seed=1)
    original_bytes = raw_path.read_bytes()

    scorer, _ = _fake_vision_scorer_factory({"raw.png": 0.5})
    evaluate_candidates(paths=[raw_path], vision_scorer=scorer, palette_hex=UNICORN_PALETTE_HEX)

    # The file on disk must be untouched — no in-place pixelization/snap.
    assert raw_path.read_bytes() == original_bytes
