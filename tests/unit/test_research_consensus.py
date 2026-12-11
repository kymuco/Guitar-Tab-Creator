from copy import deepcopy

import pytest

from tab_refiner.research_consensus import consensus_review


def result(target=62, onset=100000, actionable=True, strong=False):
    return {
        "proposals": [{"kind": "pitch", "event_id": "a", "target_midi": target,
                       "actionable": actionable, "pitch_status": "strong_audio" if strong else "alternatives",
                       "observation_ids": ["o"]}],
        "matches": [{"event_id": "a", "midi": target, "onset_us": onset,
                     "offset_us": onset + 200000, "observation_ids": ["o"]}],
    }


def test_agreement_preserves_original_proposal_and_inputs():
    base, short = result(strong=True), result(onset=130000)
    before = deepcopy((base, short))
    out = consensus_review(base, short)
    assert out["proposals"] == base["proposals"]
    assert (base, short) == before


@pytest.mark.parametrize("short", [result(target=63), result(onset=200000), result(actionable=False)])
def test_conflict_blocks_without_erasing_proposal(short):
    out = consensus_review(result(), short)
    assert not out["proposals"][0]["actionable"]
    assert out["proposals"][0]["target_midi"] == 62
    assert out["proposals"][0]["pitch_status"] == "insufficient"


def test_cannot_reactivate_blocked_or_add_new_edits():
    base = result(actionable=False)
    assert not consensus_review(base, result())["proposals"][0]["actionable"]
    assert consensus_review({"proposals": [], "matches": []}, result())["proposals"] == []


def test_shared_observation_blocks():
    short = result()
    short["matches"].append({**short["matches"][0], "event_id": "b"})
    assert not consensus_review(result(), short)["proposals"][0]["actionable"]
