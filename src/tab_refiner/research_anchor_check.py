"""R8 research-only anchor diagnostic; never changes a manual anchor."""

from copy import deepcopy

from .alignment import compare_draft
from .domain import rational_value
from .research_consensus import unique_matches


def anchor_status(anchor, event_id, alternative, *, tolerance_us=100000):
    if tolerance_us < 0:
        raise ValueError("negative tolerance")
    match = unique_matches(alternative).get(event_id)
    if match is None:
        return {"status": "unknown", "delta_us": None}
    delta = match["onset_us"] - anchor["time_us"]
    return {
        "status": "conflict" if abs(delta) > tolerance_us else "supported",
        "delta_us": delta,
    }


def diagnose_anchors(state, features, config, start_us, end_us, cancel):
    """Leave one anchor out at a time; compare unique matched onset evidence.

    Only selected-track, unambiguous event beats can be diagnosed. Support is
    agreement with a correlated alignment, not proof of anchor correctness.
    """
    by_beat = {}
    for event in state["score"]["events"]:
        if event["track"] == state["selected_track"]:
            beat = rational_value(event["beat_position"])
            by_beat.setdefault(beat, []).append(state["event_ids"][event["address"]])
    anchors = state["anchors"]
    output = []
    for i, anchor in enumerate(anchors):
        event_ids = by_beat.get(rational_value(anchor["beat"]), [])
        if len(anchors) < 2 or len(event_ids) != 1:
            result = {"status": "unknown", "delta_us": None}
        else:
            draft = deepcopy(state)
            draft["anchors"].pop(i)
            alternative = compare_draft(draft, features, config, start_us, end_us, cancel)
            result = anchor_status(
                anchor, event_ids[0], alternative, tolerance_us=config.onset_tolerance_ms * 1000
            )
        output.append({"anchor_index": i, **result})
    return output
