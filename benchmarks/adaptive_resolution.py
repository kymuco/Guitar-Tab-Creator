"""R2 paired evaluation; fixed parameters, no truth in inference."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmarks.egset12 import FILES, fetch, metrics, pcm, read_notes
from benchmarks.research_audio import generated
from tab_refiner.adaptive_resolution import ALGORITHM, adaptive_observations
from tab_refiner.audio import HOP, RATE, AudioConfig, extract_features, midi_frequency, segment_frames
from tab_refiner.research_audio import short_window_frames

MODES = ("baseline", "short", "adaptive", "conservative")
SEEDS = (61401, 61402, 61403)


def mixed():
    for seed in SEEDS:
        for timbre in ("clean", "weak_fundamental"):
            rng = np.random.default_rng(seed)
            pitches = rng.choice([28, 33, 40, 45, 52, 55, 60, 64, 69, 76], size=24)
            durations = (60, 90, 150, 350) * 6
            start = 200000
            samples = np.zeros(round((400000 + sum(durations) * 1000 + 240000) * 0.0441),
                               dtype=np.float32)
            truth = []
            for midi, ms in zip(pitches, durations):
                duration = ms * 1000
                count = round(duration * 0.0441)
                t = np.arange(count) / 44100
                f = float(midi_frequency(midi))
                env = np.minimum(t / 0.003, 1) * np.minimum((count / 44100 - t) / 0.006, 1)
                fundamental = 1.0 if timbre == "clean" else 0.08
                tone = (fundamental * np.sin(2 * np.pi * f * t)
                        + 0.7 * np.sin(4 * np.pi * f * t)
                        + 0.35 * np.sin(6 * np.pi * f * t)) * env * 0.2
                i = round(start * 0.0441)
                samples[i : i + count] += tone.astype(np.float32)
                truth.append({"midi": int(midi), "onset_us": start, "offset_us": start + duration})
                start += duration + 10000
            samples += rng.normal(0, 0.0002, len(samples)).astype(np.float32)
            yield f"{seed}-{timbre}", samples, truth


def subsets(predicted, truth):
    """Use global one-to-one pitch/onset matching, then attribute TP to truth subsets."""
    matrix = np.full((len(truth), len(predicted)), 1e6)
    for i, target in enumerate(truth):
        for j, observed in enumerate(predicted):
            delta = abs(target["onset_us"] - observed["onset_us"])
            if delta <= 50000 and abs(target["midi"] - observed["midi"]) <= 0.5:
                matrix[i, j] = delta
    rows, cols = linear_sum_assignment(matrix)
    matched = {int(i) for i, j in zip(rows, cols) if matrix[i, j] < 1e6}
    result = {}
    for name, test in (
        ("low", lambda n: n["midi"] <= 55),
        ("fast", lambda n: n["offset_us"] - n["onset_us"] <= 90000),
    ):
        members = {i for i, note in enumerate(truth) if test(note)}
        result[name] = {"tp": len(members & matched), "reference": len(members)}
    return result


def compare(identifier, samples, truth, *, fmin=65):
    config = AudioConfig(profile="mono-clean", fmin=fmin)
    baseline = extract_features(samples, config)
    frames = short_window_frames(samples, config, baseline)
    short = segment_frames(frames, np.asarray(baseline["flux"]), 0, HOP / RATE * 1e6)
    adaptive, choices = adaptive_observations(samples, config, baseline, short_frames=frames)
    conservative, strict = adaptive_observations(
        samples, config, baseline, conservative=True, short_frames=frames
    )
    row = {"id": identifier, "decisions": dict(Counter(choices)),
           "conservative_decisions": dict(Counter(strict)), "frames": len(frames)}
    for name, predicted in zip(MODES, (baseline["observations"], short, adaptive, conservative)):
        row[name] = {**metrics(predicted, truth), "subsets": subsets(predicted, truth)}
    return row


def summarize(rows):
    summary = {}
    for mode in MODES:
        reference = sum(r[mode]["reference"] for r in rows)
        predicted = sum(r[mode]["predicted"] for r in rows)
        out = {"reference": reference, "predicted": predicted}
        for key in ("pitch_onset", "pitch_onset_offset"):
            tp = sum(r[mode][key]["tp"] for r in rows)
            out[key] = {"tp": tp, "precision": tp / predicted if predicted else None,
                        "recall": tp / reference, "f1": 2 * tp / (reference + predicted)}
        for key in ("low", "fast"):
            count = sum(r[mode]["subsets"][key]["reference"] for r in rows)
            tp = sum(r[mode]["subsets"][key]["tp"] for r in rows)
            out[key] = {"tp": tp, "reference": count, "recall": tp / count if count else None}
        summary[mode] = out
    for key in ("decisions", "conservative_decisions"):
        counts = Counter()
        for row in rows:
            counts.update(row[key])
        summary[key] = dict(counts)
    summary["frames"] = sum(r["frames"] for r in rows)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    groups = {"mixed": [], "rapid": [], "external": []}
    for name, fixtures, fmin in (("mixed", mixed(), 25), ("rapid", generated(), 65)):
        for identifier, samples, truth in fixtures:
            groups[name].append(compare(identifier, samples, truth, fmin=fmin))
    for identifier, (wav_hash, jams_hash) in FILES.items():
        audio, labels = fetch(identifier + ".wav", wav_hash), fetch(identifier + ".jams", jams_hash)
        row = compare(identifier, pcm(audio), read_notes(json.loads(labels)))
        row["audio_sha256"] = hashlib.sha256(audio).hexdigest()
        row["annotation_sha256"] = hashlib.sha256(labels).hexdigest()
        groups["external"].append(row)
        print(json.dumps({"external_case": row}, allow_nan=False), flush=True)
    summaries = {name: summarize(rows) for name, rows in groups.items()}
    mixed_f1 = summaries["mixed"]["adaptive"]["pitch_onset"]["f1"]
    better_mixed = all(mixed_f1 > summaries["mixed"][m]["pitch_onset"]["f1"]
                       for m in ("baseline", "short"))
    no_large_loss = all(summaries[g]["adaptive"]["pitch_onset"]["f1"]
                        >= summaries[g]["short"]["pitch_onset"]["f1"] - 0.02
                        for g in ("rapid", "external"))
    report = {
        "algorithm": ALGORITHM, "seeds": SEEDS, "groups": groups, "summaries": summaries,
        "development_criterion": {"better_mixed": better_mixed, "no_large_loss": no_large_loss,
                                  "passed": better_mixed and no_large_loss},
        "scope": "synthetic PCM and reused external development subset; no draft or video",
        "production_promoted": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({"summaries": summaries, "development_criterion": report["development_criterion"]},
                     allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
