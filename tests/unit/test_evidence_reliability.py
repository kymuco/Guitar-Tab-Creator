from copy import deepcopy

import pytest

from tab_refiner.evidence_reliability import reweight_segment


def candidate(midi, fret, audio, visual, periodicity):
    return {
        "kind": "note", "midi": midi, "string": 1, "fret": fret,
        "components": {"audio": audio, "visual": visual, "draft": 0.0, "rhythm": 0.0},
        "cost": 2.0 * audio * periodicity + 1.2 * visual,
    }


def fixture(periodicity=0.95, visual=1.0):
    return {
        "onset_us": 0, "audio_periodicity": periodicity,
        "candidates": [
            candidate(64, 0, 0.0, visual, periodicity),
            candidate(76, 12, 1.0, 0.0, periodicity),
            {"kind": "unknown", "cost": 1.25, "components": {}},
        ],
    }


def test_conflicting_strong_audio_reduces_visual_only():
    original = fixture()
    before = deepcopy(original)
    result = reweight_segment(original)
    assert original == before
    assert result["reliability_audit"]["visual_multiplier"] < 1.0
    assert result["candidates"][0]["cost"] < original["candidates"][0]["cost"]
    assert result["candidates"][1]["cost"] == original["candidates"][1]["cost"]
    assert result["candidates"][2] == original["candidates"][2]
    assert all(
        {k: v for k, v in new.items() if k != "cost"} ==
        {k: v for k, v in old.items() if k != "cost"}
        for new, old in zip(result["candidates"], original["candidates"])
    )


@pytest.mark.parametrize("periodicity,visual", [(0.3, 1.0), (0.95, 0.0)])
def test_no_unsupported_discount(periodicity, visual):
    original = fixture(periodicity, visual)
    result = reweight_segment(original)
    assert result["candidates"] == original["candidates"]
    assert result["reliability_audit"]["visual_multiplier"] == 1.0


def test_agreeing_alternative_same_pitch_keeps_visual_evidence():
    original = fixture()
    original["candidates"].append(candidate(64, 5, 0.0, 0.0, 0.95))
    result = reweight_segment(original)
    assert result["candidates"] == original["candidates"]


def test_invalid_components_rejected():
    original = fixture()
    original["candidates"][0]["components"]["visual"] = float("nan")
    with pytest.raises(ValueError):
        reweight_segment(original)


def test_no_note_is_not_promoted():
    segment = {"onset_us": 0, "audio_periodicity": 0.9,
               "candidates": [{"kind": "unknown", "cost": 1.25, "components": {}}]}
    assert reweight_segment(segment)["candidates"] == segment["candidates"]
