from copy import deepcopy

from benchmarks.draft_correction_r4 import make_draft, score_proposals


def notes():
    return [{"midi": 60 + i % 4, "onset_us": i * 100000, "offset_us": (i + 1) * 100000}
            for i in range(12)]


def test_draft_corruption_fixed_and_playable():
    truth = notes()
    before = deepcopy(truth)
    state, labels = make_draft(truth, 61521, 0.25)
    assert make_draft(truth, 61521, 0.25) == (state, labels)
    assert truth == before
    assert sum(x["before"] != x["target"] for x in labels.values()) == 3
    for event in state["score"]["events"]:
        assert 0 <= event["fret"] <= 24
        assert state["score"]["tracks"][0]["tuning"][event["string"] - 1] + event["fret"] == event["base_midi"]
    assert not state["timing"] and not state["anchors"]


def test_scoring_correct_harmful_and_blocked():
    labels = {
        "a": {"before": 61, "target": 60},
        "b": {"before": 64, "target": 64},
        "c": {"before": 70, "target": 69},
    }
    result = {"proposals": [
        {"kind": "pitch", "event_id": "a", "target_midi": 60, "actionable": True, "pitch_status": "strong_audio"},
        {"kind": "pitch", "event_id": "b", "target_midi": 65, "actionable": True, "pitch_status": "alternatives"},
        {"kind": "pitch", "event_id": "c", "target_midi": 69, "actionable": False, "pitch_status": "insufficient"},
    ]}
    counts = score_proposals(result, labels)
    assert counts["wrong_before"] == 2
    assert counts["actionable"] == 2
    assert counts["correct"] == 1
    assert counts["harm_clean"] == 1
    assert counts["wrong_after_accept_all"] == 2
    assert counts["strong_correct"] == counts["strong_actionable"] == 1


def test_clean_control():
    _, labels = make_draft(notes(), 61521, 0.0)
    counts = score_proposals({"proposals": []}, labels)
    assert counts["wrong_before"] == counts["wrong_after_accept_all"] == 0
    assert counts["events"] == 12
