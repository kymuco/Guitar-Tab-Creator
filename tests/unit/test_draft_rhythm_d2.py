"""D2 grid hypotheses, not a claimed beat/downbeat detector."""

import pytest

from tab_refiner.research_draft_rhythm import suggest_grids


def attacks(ticks, origin=200000, step=125000):
    return [origin + t * step for t in ticks]


def test_exact_sixteenth_pattern_retains_multiple_tempo_interpretations():
    result = suggest_grids(attacks([0, 1, 3, 4, 7, 10, 13, 16]))
    assert result["status"] == "ambiguous"
    assert result["selected_bpm"] is None
    assert result["origin_us"] == 200000
    hypotheses = {h["bpm"]: h for h in result["hypotheses"]}
    assert hypotheses[120]["median_error_us"] == 0
    assert hypotheses[240]["median_error_us"] == 0
    assert hypotheses[120]["collision_count"] == 0


def test_sparse_attacks_abstain():
    assert suggest_grids([0, 500000, 1000000])["status"] == "insufficient"
    assert suggest_grids([0, 10000, 20000, 30000, 40000, 50000])["status"] == "insufficient"


def test_collision_excludes_grid():
    result = suggest_grids([0, 10000, 500000, 1000000, 1500000, 2000000, 2500000])
    assert result["status"] == "no_fit"
    assert result["hypotheses"] == []
    assert result["selected_bpm"] is None


@pytest.mark.parametrize("times", [[-1], [True], [3, 2], [3, 3], [120000001], [1.0]])
def test_invalid_times(times):
    with pytest.raises(ValueError):
        suggest_grids(times)


def test_jitter_does_not_claim_unique_tempo():
    times = attacks([0, 1, 3, 4, 7, 10, 13, 16])
    times = [t + (i % 3 - 1) * 2500 for i, t in enumerate(times)]
    result = suggest_grids(times)
    assert any(h["bpm"] == 120 for h in result["hypotheses"])
    assert result["selected_bpm"] is None
