from copy import deepcopy

from tab_refiner.research_anchor_check import anchor_status


def test_supported_and_conflict():
    anchor = {"time_us": 300000}
    match = {"event_id": "a", "onset_us": 400000, "observation_ids": ["o"]}
    result = {"matches": [match]}
    before = deepcopy(result)
    assert anchor_status(anchor, "a", result)["status"] == "supported"
    assert anchor_status({"time_us": 299999}, "a", result)["status"] == "conflict"
    assert result == before


def test_missing_and_shared_not_treated_as_support():
    anchor = {"time_us": 300000}
    match = {"event_id": "a", "onset_us": 300000, "observation_ids": ["o"]}
    assert anchor_status(anchor, "a", {"matches": []})["status"] == "unknown"
    assert anchor_status(anchor, "a", {"matches": [match, {**match, "event_id": "b"}]})["status"] == "unknown"
    assert anchor_status(anchor, "a", {"matches": [{**match, "observation_ids": ["o", "p"]}]})["status"] == "unknown"
