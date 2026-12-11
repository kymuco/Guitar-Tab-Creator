"""R5 research-only agreement filter; no automatic application of edits."""

from collections import Counter, defaultdict
from copy import deepcopy


def unique_matches(result):
    by_event = defaultdict(list)
    used = Counter()
    for match in result["matches"]:
        by_event[match["event_id"]].append(match)
        used.update(match["observation_ids"])
    return {
        event: matches[0]
        for event, matches in by_event.items()
        if len(matches) == 1
        and len(matches[0]["observation_ids"]) == 1
        and used[matches[0]["observation_ids"][0]] == 1
    }


def consistent_time(a, b):
    shorter = min(a["offset_us"] - a["onset_us"], b["offset_us"] - b["onset_us"])
    overlap = min(a["offset_us"], b["offset_us"]) - max(a["onset_us"], b["onset_us"])
    return shorter > 0 and abs(a["onset_us"] - b["onset_us"]) <= 50000 and overlap >= shorter * 0.5


def consensus_review(baseline, short):
    """Retain only corroborated baseline edits; never create or upgrade one."""
    output = deepcopy(baseline)
    base_matches, short_matches = unique_matches(baseline), unique_matches(short)
    alternatives = defaultdict(list)
    for p in short["proposals"]:
        if p["kind"] == "pitch" and p["actionable"]:
            alternatives[p["event_id"]].append(p)
    for p in output["proposals"]:
        if p["kind"] != "pitch" or not p["actionable"]:
            continue
        event = p["event_id"]
        candidates = alternatives[event]
        a, b = base_matches.get(event), short_matches.get(event)
        agreed = (
            len(candidates) == 1 and candidates[0]["target_midi"] == p["target_midi"]
            and a is not None and b is not None
            and a["observation_ids"] == p["observation_ids"]
            and b["observation_ids"] == candidates[0]["observation_ids"]
            and consistent_time(a, b)
        )
        if not agreed:
            p["actionable"] = False
            p["pitch_status"] = "insufficient"
            p["research_review_reason"] = "window_agreement_not_established"
    return output


def strong_review(baseline):
    output = deepcopy(baseline)
    for p in output["proposals"]:
        if p["kind"] == "pitch" and p["actionable"] and p["pitch_status"] != "strong_audio":
            p["actionable"] = False
            p["research_review_reason"] = "not_strong_audio"
    return output
