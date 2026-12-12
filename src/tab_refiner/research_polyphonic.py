"""Conservative second-voice hypotheses; no write authority or string identity."""

from math import log2

import numpy as np
from scipy import fft, signal

from .audio import HOP, RATE

WINDOW = 2048
NFFT = 8192
FRET_COUNT = 24


def _frequency(midi):
    return 440 * 2 ** ((midi - 69) / 12)


def _near(a, b):
    return abs(1200 * log2(a / b)) <= 35


def _fingerings(midi, tuning):
    return [
        {"string": i, "fret": midi - p}
        for i, p in enumerate(tuning, 1) if 0 <= midi - p <= FRET_COUNT
    ]


def secondary_pitch(peaks, primary, tuning):
    """Find one independently supported fundamental, or abstain."""
    f = _frequency(primary)
    explained = [f * n for n in range(1, 9)]
    primary_strings = {p["string"] for p in _fingerings(primary, tuning)}
    if not primary_strings:
        return None
    independent = [(hz, amp) for hz, amp in peaks if not any(_near(hz, h) for h in explained)]
    for hz, amp in sorted(independent, key=lambda p: (-p[1], p[0])):
        midi = round(69 + 12 * log2(hz / 440))
        target = _frequency(midi)
        if not _near(hz, target) or midi == primary:
            continue
        if not any(s != p["string"] for s in primary_strings for p in _fingerings(midi, tuning)):
            continue
        if any(_near(f, target * n) for n in range(2, 9)):
            continue
        if any(_near(h, 2 * target) and power >= 0.25 * amp for h, power in independent):
            return midi
    return None


def _peaks(frame, window):
    spectrum = np.abs(fft.rfft(frame * window, n=NFFT))
    maximum = float(spectrum.max())
    if maximum <= 1e-8 or float(np.std(frame)) < 0.0003:
        return []
    indexes, _ = signal.find_peaks(spectrum, height=0.12 * maximum, prominence=0.02 * maximum)
    result = []
    for i in indexes:
        a, b, c = spectrum[i-1:i+2]
        denominator = a - 2 * b + c
        shift = float(np.clip(0.5 * (a - c) / denominator, -0.5, 0.5)) if denominator else 0.0
        hz = (int(i) + shift) * RATE / NFFT
        if 60 <= hz <= 6000:
            result.append((hz, float(b)))
    return result


def secondary_notes(samples, primary, tuning):
    """Track independently supported secondary pitches in active primary spans."""
    samples = np.asarray(samples)
    if (
        samples.ndim != 1 or not 1 <= len(samples) <= 44100 * 120
        or not np.issubdtype(samples.dtype, np.number) or np.iscomplexobj(samples)
        or not np.isfinite(samples).all()
        or not isinstance(tuning, (list, tuple)) or not 4 <= len(tuning) <= 6
        or any(type(p) is not int or not 0 <= p <= 127 for p in tuning)
        or not isinstance(primary, list) or len(primary) > 2400
    ):
        raise ValueError("invalid bounded mono PCM, tuning or primary observations")
    duration = round(len(samples) / 44100 * 1e6)
    for row in primary:
        if (
            type(row["midi"]) is not int or not 0 <= row["midi"] <= 127
            or type(row["onset_us"]) is not int or type(row["offset_us"]) is not int
            or not 0 <= row["onset_us"] < row["offset_us"] <= duration + 10000
        ):
            raise ValueError("invalid primary note")
    if not primary:
        return []
    mono = signal.resample_poly(samples.astype(np.float32) - np.mean(samples), 1, 2)
    padded = np.pad(mono, (WINDOW // 2, WINDOW // 2))
    window = signal.windows.hann(WINDOW, sym=False)
    ordered = sorted(primary, key=lambda p: p["onset_us"])
    cursor, active, output = 0, [], []
    run = None
    step = HOP / RATE * 1e6

    def flush():
        if run is None or run["frames"] < 8:
            return
        end = min(run["end"], duration, round(run["last"] + step))
        if end > run["start"]:
            output.append({
                "midi": run["midi"], "onset_us": run["start"], "offset_us": end,
                "frames": run["frames"], "source_id": f"secondary-{len(output)}",
                "fingerings": _fingerings(run["midi"], tuning), "selected_fingering": None,
                "evidence": "independent fundamental and second harmonic; provisional",
            })

    for center in range(0, len(mono), HOP):
        time_us = round(center / RATE * 1e6)
        while cursor < len(ordered) and ordered[cursor]["onset_us"] <= time_us:
            active.append((cursor, ordered[cursor]))
            cursor += 1
        active = [(i, p) for i, p in active if p["offset_us"] > time_us]
        pitch = None
        if len(active) == 1:
            index, p = active[0]
            pitch = secondary_pitch(_peaks(padded[center:center+WINDOW], window), p["midi"], tuning)
        if pitch is None or run is None or (run["midi"], run["primary"]) != (pitch, index):
            flush()
            run = None
        if pitch is not None:
            if run is None:
                run = {"midi": pitch, "primary": index, "start": time_us,
                       "end": p["offset_us"], "frames": 0}
            run["frames"] += 1
            run["last"] = time_us
    flush()
    return output
