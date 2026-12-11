"""Paired DSP evaluation on pinned external recordings and fixed rapid PCM fixtures."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.egset12 import FILES, fetch, metrics, pcm, read_notes
from tab_refiner.audio import ALGORITHM as BASELINE
from tab_refiner.audio import AudioConfig, extract_features, midi_frequency
from tab_refiner.research_audio import ALGORITHM, short_window_observations

SEEDS = (61301, 61302, 61303)


def generated():
    for seed in SEEDS:
        for duration_ms in (60, 90, 150):
            for timbre in ("clean", "weak_fundamental"):
                rng = np.random.default_rng(seed)
                pitches = rng.choice([45, 52, 55, 60, 64, 67, 69, 72, 76], size=12)
                duration = duration_ms * 1000
                start = 200000
                samples = np.zeros(round((start + 12 * (duration + 10000) + 200000) * 0.0441), dtype=np.float32)
                truth = []
                for midi in pitches:
                    frequency = float(midi_frequency(midi))
                    count = round(duration * 0.0441)
                    t = np.arange(count) / 44100
                    envelope = np.minimum(t / 0.003, 1) * np.minimum((count / 44100 - t) / 0.006, 1)
                    fundamental = 1.0 if timbre == "clean" else 0.08
                    tone = (
                        fundamental * np.sin(2 * np.pi * frequency * t)
                        + 0.7 * np.sin(4 * np.pi * frequency * t)
                        + 0.35 * np.sin(6 * np.pi * frequency * t)
                    ) * envelope * 0.2
                    i = round(start * 0.0441)
                    samples[i : i + count] += tone.astype(np.float32)
                    truth.append({"midi": int(midi), "onset_us": start, "offset_us": start + duration})
                    start += duration + 10000
                samples += rng.normal(0, 0.0002, len(samples)).astype(np.float32)
                yield f"{seed}-{duration_ms}-{timbre}", samples, truth


def compare(identifier, samples, truth):
    config = AudioConfig(profile="mono-clean")
    start = perf_counter()
    baseline = extract_features(samples, config)
    row = {
        "id": identifier,
        "baseline": metrics(baseline["observations"], truth),
        "baseline_seconds": perf_counter() - start,
    }
    for name, harmonic in (("short_yin", False), ("short_harmonic", True)):
        start = perf_counter()
        observations = short_window_observations(samples, config, baseline, harmonic=harmonic)
        row[name] = metrics(observations, truth)
        row[name + "_additional_seconds"] = perf_counter() - start
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    synthetic = []
    for identifier, samples, truth in generated():
        row = compare(identifier, samples, truth)
        synthetic.append(row)
    external = []
    for identifier, (wav_hash, jams_hash) in FILES.items():
        audio, labels = fetch(identifier + ".wav", wav_hash), fetch(identifier + ".jams", jams_hash)
        row = compare(identifier, pcm(audio), read_notes(json.loads(labels)))
        row["audio_sha256"] = hashlib.sha256(audio).hexdigest()
        row["annotation_sha256"] = hashlib.sha256(labels).hexdigest()
        external.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    summary = []
    for ms in (60, 90, 150):
        for timbre in ("clean", "weak_fundamental"):
            rows = [r for r in synthetic if r["id"].endswith(f"-{ms}-{timbre}")]
            group = {"duration_ms": ms, "timbre": timbre}
            for mode in ("baseline", "short_yin", "short_harmonic"):
                tp = sum(r[mode]["pitch_onset"]["tp"] for r in rows)
                count = sum(r[mode]["reference"] + r[mode]["predicted"] for r in rows)
                group[mode] = 2 * tp / count
            summary.append(group)
    report = {
        "algorithm": ALGORITHM, "baseline": BASELINE, "seeds": SEEDS,
        "synthetic": synthetic, "synthetic_summary": summary, "external": external,
        "scope": "EGSet12 R0 subset reused for development; generated rapid notes; no draft or video",
        "production_promoted": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
