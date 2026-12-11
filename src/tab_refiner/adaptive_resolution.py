"""Research-only selection between independently decoded YIN resolutions."""

from copy import deepcopy
from math import isfinite

from .audio import HOP, RATE, segment_frames
from .research_audio import short_window_frames

ALGORITHM = "adaptive-resolution-r2"


def select_frames(long_frames, short_frames, flux, *, conservative=False):
    """Return independent frame copies and decision labels, not probabilities.

    Conflict abstention is optional and precedes transient selection. A voiced
    estimate from only one resolution is not agreement; it is a fallback.
    """
    if not len(long_frames) == len(short_frames) == len(flux):
        raise ValueError("frame grids must agree")
    if any(not isfinite(value) or value < 0 for value in flux):
        raise ValueError("invalid flux")
    selected, decisions = [], []
    for i, (long, short) in enumerate(zip(long_frames, short_frames)):
        a, b = long["midi"], short["midi"]
        if any(p is not None and not isfinite(p) for p in (a, b)):
            raise ValueError("invalid pitch")
        conflict = a is not None and b is not None and abs(a - b) >= 1.0
        transient = max(flux[max(0, i - 4) : i + 5]) >= 0.6
        if a is None and b is None:
            source, reason = short, "unvoiced"
        elif a is None:
            source, reason = short, "short_only"
        elif b is None:
            source, reason = long, "long_only"
        elif conservative and conflict:
            source, reason = short, "abstain_conflict"
        elif transient:
            source, reason = short, "short_transient"
        elif max(a, b) <= 55 and abs(a - b) <= 0.5:
            source, reason = long, "long_low_agreement"
        elif conflict:
            source, reason = short, "short_conflict"
        else:
            source, reason = short, "short_other"
        frame = deepcopy(source)
        if reason == "abstain_conflict":
            frame.update(midi=None, periodicity=0.0, candidates=[
                {"midi": None, "periodicity": 0.0, "score": 1.0}
            ])
        selected.append(frame)
        decisions.append(reason)
    return selected, decisions


def adaptive_observations(samples, config, baseline, *, conservative=False, short_frames=None):
    """Use the production segmenter; never feed labels into window selection."""
    import numpy as np

    if short_frames is None:
        short_frames = short_window_frames(samples, config, baseline)
    frames, decisions = select_frames(
        baseline["frames"], short_frames, baseline["flux"], conservative=conservative
    )
    observations = segment_frames(frames, np.asarray(baseline["flux"]), 0, HOP / RATE * 1e6)
    return observations, decisions
