"""Bounded temporal decoding of joint spectral hypotheses; research only."""

from math import isfinite

import numpy as np
from scipy import signal

from .audio import RATE
from .research_draft_free import candidates
from .research_joint_pitches import joint_hypotheses
from .research_polyphonic import WINDOW, _peaks

HOP = 440
CHANGE_COST = .2


def _cost(a, b):
    return CHANGE_COST * len(set(a) ^ set(b))


def decode_frames(frames):
    """Exact best path over supplied hypotheses and explicit silence."""
    if not isinstance(frames, list) or len(frames) > 6100:
        raise ValueError("invalid frame count")
    previous = {(): 0.0}
    back = []
    for frame in frames:
        if not isinstance(frame, list) or len(frame) > 5:
            raise ValueError("invalid hypotheses")
        options = {(): 0.0}
        for row in frame:
            if not isinstance(row, dict) or not {"pitches", "score"} <= row.keys():
                raise ValueError("invalid hypothesis fields")
            pitches, score = row["pitches"], row["score"]
            if (
                not isinstance(pitches, list) or not 1 <= len(pitches) <= 3
                or any(type(p) is not int or not 0 <= p <= 127 for p in pitches)
                or sorted(set(pitches)) != pitches
                or type(score) not in (int, float) or not isfinite(score) or not 0 < score <= 1
                or tuple(pitches) in options
            ):
                raise ValueError("invalid pitch set or score")
            options[tuple(pitches)] = score
        current, pointers = {}, {}
        for state, emission in options.items():
            best = max(previous, key=lambda p: previous[p] - _cost(p, state))
            current[state] = previous[best] - _cost(best, state) + emission
            pointers[state] = best
        back.append(pointers)
        previous = current
    state = max(previous, key=lambda p: previous[p] - _cost(p, ()))
    path = []
    for pointers in reversed(back):
        path.append(state)
        state = pointers[state]
    return list(reversed(path))


def joint_notes(samples, tuning, fret_count, capo):
    """Infer provisional fixed-pitch runs from a bounded mono recording."""
    candidates([], tuning, fret_count, capo)
    samples = np.asarray(samples)
    if (
        samples.ndim != 1 or not 1 <= len(samples) <= 44100 * 120
        or not np.issubdtype(samples.dtype, np.number) or np.iscomplexobj(samples)
        or not np.isfinite(samples).all()
    ):
        raise ValueError("invalid bounded mono PCM")
    duration = round(len(samples) / 44100 * 1e6)
    mono = signal.resample_poly(samples.astype(np.float32) - np.mean(samples), 1, 2)
    padded = np.pad(mono, (WINDOW // 2, WINDOW // 2))
    window = signal.windows.hann(WINDOW, sym=False)
    frames = []
    for center in range(0, len(mono), HOP):
        peaks = sorted(_peaks(padded[center:center+WINDOW], window), key=lambda p: (-p[1], p[0]))[:64]
        frames.append(joint_hypotheses(peaks, tuning, fret_count, capo)["hypotheses"])
    path = decode_frames(frames)
    active, notes = {}, []

    def close(pitch, start, end):
        if end - start < 3:
            return
        onset = min(duration, round(start * HOP / RATE * 1e6))
        offset = min(duration, round(end * HOP / RATE * 1e6))
        if offset <= onset:
            return
        notes.append({
            "midi": pitch, "onset_us": onset, "offset_us": offset,
            "frames": end - start, "selected_fingering": None,
            "fingerings": [
                {"string": s, "fret": pitch - p - capo}
                for s, p in enumerate(tuning, 1) if capo <= pitch - p <= fret_count
            ],
            "evidence": "joint spectral path; provisional",
        })

    for index, state in enumerate([*path, ()]):
        for pitch in sorted(set(active) - set(state)):
            close(pitch, active.pop(pitch), index)
        for pitch in state:
            active.setdefault(pitch, index)
    notes.sort(key=lambda n: (n["onset_us"], n["midi"], n["offset_us"]))
    for index, note in enumerate(notes):
        note["source_id"] = f"joint-{index}"
    return notes
