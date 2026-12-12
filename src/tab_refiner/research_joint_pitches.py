"""Bounded simultaneous pitch-set ranking; no confirmed musical events."""

from itertools import combinations
from math import fsum, isfinite, log2

from .research_draft_free import candidates


def _hz(pitch):
    return 440 * 2 ** ((pitch - 69) / 12)


def _near(frequency, target):
    return abs(1200 * log2(frequency / target)) <= 35


def _possible(strings, used=frozenset()):
    if not strings:
        return True
    return any(_possible(strings[1:], used | {s}) for s in strings[0] if s not in used)


def joint_hypotheses(peaks, tuning, fret_count, capo):
    """Rank entire pitch sets, counting explained spectral amplitude only once."""
    candidates([], tuning, fret_count, capo)
    if not isinstance(peaks, (list, tuple)) or len(peaks) > 64:
        raise ValueError("expected at most 64 measured peaks")
    data = []
    for peak in peaks:
        if not isinstance(peak, (tuple, list)) or len(peak) != 2:
            raise ValueError("invalid peak fields")
        hz, amplitude = peak
        if (
            type(hz) not in (int, float) or not isfinite(hz) or not 1 <= hz <= 12000
            or type(amplitude) not in (int, float) or not isfinite(amplitude) or not 0 <= amplitude <= 1e12
        ):
            raise ValueError("invalid peak evidence")
        if amplitude > 0:
            data.append((float(hz), float(amplitude)))
    data.sort()
    report = {
        "schema": "joint-pitch-hypotheses-d4b.v1",
        "selected_pitches": None, "hypotheses": [], "write_authority": False,
    }
    total = fsum(amplitude for _, amplitude in data)
    if not total:
        return report
    possible = {}
    for frequency, amplitude in data:
        pitch = round(69 + 12 * log2(frequency / 440))
        if not 0 <= pitch <= 127 or not _near(frequency, _hz(pitch)):
            continue
        strings = tuple(s for s, p in enumerate(tuning, 1) if capo <= pitch - p <= fret_count)
        if not strings:
            continue
        if not any(_near(h, 2 * _hz(pitch)) and a >= .25 * amplitude for h, a in data):
            continue
        if pitch not in possible or amplitude > possible[pitch][0]:
            covered = frozenset(
                i for i, (h, _) in enumerate(data)
                if any(_near(h, n * _hz(pitch)) for n in range(1, 9))
            )
            possible[pitch] = (amplitude, strings, covered)
    shortlist = sorted(possible, key=lambda p: (-possible[p][0], p))[:12]
    rows = []
    for size in range(1, min(3, len(shortlist)) + 1):
        for pitches in combinations(sorted(shortlist), size):
            if not _possible(tuple(possible[p][1] for p in pitches)):
                continue
            covered = frozenset().union(*(possible[p][2] for p in pitches))
            fraction = fsum(data[i][1] for i in sorted(covered)) / total
            score = fraction - .15 * size
            if score > 0:
                rows.append({
                    "pitches": list(pitches), "explained_fraction": fraction,
                    "score": score, "covered_peak_count": len(covered),
                })
    rows.sort(key=lambda r: (-r["score"], len(r["pitches"]), r["pitches"]))
    report["hypotheses"] = rows[:5]
    return report
