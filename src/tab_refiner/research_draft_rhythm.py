"""Bounded, provisional constant-tempo grid hypotheses from measured attacks."""

from itertools import pairwise
from math import ceil
from statistics import median


def _nearest(numerator, denominator):
    quotient, remainder = divmod(numerator, denominator)
    return quotient + int(2 * remainder > denominator or (2 * remainder == denominator and quotient % 2))


def suggest_grids(onsets):
    """Rank fitting grids; no BPM is automatically selected."""
    if (
        not isinstance(onsets, list) or len(onsets) > 2400
        or any(type(t) is not int or not 0 <= t <= 120_000_000 for t in onsets)
        or any(a >= b for a, b in pairwise(onsets))
    ):
        raise ValueError("expected strictly increasing bounded attack times")
    origin = onsets[0] if onsets else None
    report = {
        "schema": "draft-rhythm-d2.v1", "origin_us": origin,
        "origin_kind": "first observed attack, not inferred downbeat",
        "selected_bpm": None, "hypotheses": [], "status": "insufficient",
    }
    if len(onsets) < 6 or onsets[-1] - origin < 1_500_000:
        return report
    eligible = []
    for bpm in range(40, 241):
        ticks = [_nearest((t - origin) * bpm, 15_000_000) for t in onsets]
        collisions = len(ticks) - len(set(ticks))
        if collisions or ticks[-1] >= 1920:
            continue
        errors = sorted(
            _nearest(abs((t - origin) * bpm - tick * 15_000_000), bpm)
            for t, tick in zip(onsets, ticks, strict=True)
        )
        middle = median(errors)
        p90 = errors[ceil(0.9 * len(errors)) - 1]
        if middle <= 25000 and p90 <= 50000:
            eligible.append({
                "bpm": bpm, "median_error_us": middle, "p90_error_us": p90,
                "collision_count": collisions,
            })
    eligible.sort(key=lambda h: (h["median_error_us"], h["p90_error_us"], h["bpm"]))
    if not eligible:
        report["status"] = "no_fit"
        return report
    report["hypotheses"] = [
        h for h in eligible if h["median_error_us"] <= eligible[0]["median_error_us"] + 10000
    ]
    report["status"] = "candidate" if len(report["hypotheses"]) == 1 else "ambiguous"
    return report
