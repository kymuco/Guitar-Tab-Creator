"""Research-only visual discount based on contradictory periodic audio."""

from copy import deepcopy
from math import isfinite

ALGORITHM = "visual-conflict-discount-r1"


def reweight_segment(segment):
    """Discount a contradictory visual penalty; never add candidates or modify gates.

    Requires actual fusion candidate_states costs and components. Periodicity is
    not calibrated pitch confidence. A plausible visual alternative for the
    audio pitch prevents the discount, even if it is not the true fingering.
    """
    if "reliability_audit" in segment:
        raise ValueError("segment has already been reweighted")
    periodicity = segment["audio_periodicity"]
    if not isfinite(periodicity) or not 0 <= periodicity <= 1:
        raise ValueError("invalid periodicity")
    result = deepcopy(segment)
    notes = [c for c in result["candidates"] if c["kind"] == "note"]
    for candidate in result["candidates"]:
        if not isfinite(candidate["cost"]):
            raise ValueError("invalid cost")
    for candidate in notes:
        components = candidate["components"]
        for key in ("audio", "visual", "draft", "rhythm"):
            value = components[key]
            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError("invalid component")
        expected = (
            2 * components["audio"] * periodicity + 1.2 * components["visual"] + components["draft"]
        )
        if abs(candidate["cost"] - expected) > 1e-9 or components["rhythm"] != 0:
            raise ValueError("incompatible production cost model")
    multiplier, reason = 1.0, "no_note_candidates"
    conflict, margin = None, None
    if notes:
        best = min(c["components"]["audio"] for c in notes)
        preferred = [c for c in notes if c["components"]["audio"] <= best + 1e-9]
        pitches = {c["midi"] for c in preferred}
        others = [c["components"]["audio"] for c in notes if c["midi"] not in pitches]
        margin = min(others) - best if others else None
        conflict = min(c["components"]["visual"] for c in preferred)
        if periodicity < 0.85 or best > 0.2 or (margin is not None and margin < 0.5):
            reason = "weak_or_ambiguous_audio"
        elif conflict <= 0.25:
            reason = "compatible_or_absent_visual"
        else:
            multiplier, reason = 0.25, "strong_periodic_audio_visual_conflict"
    if multiplier < 1.0:
        for candidate in notes:
            candidate["cost"] -= 1.2 * candidate["components"]["visual"] * (1 - multiplier)
    result["reliability_audit"] = {
        "algorithm": ALGORITHM,
        "visual_multiplier": multiplier,
        "reason": reason,
        "minimum_visual_penalty": conflict,
        "audio_cost_margin": margin,
        "calibrated": False,
    }
    return result
