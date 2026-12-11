"""Frozen EGSet12 track holdout for four unchanged audio algorithms."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmarks.egset12 import fetch, pcm, read_notes
from tab_refiner.adaptive_resolution import adaptive_observations
from tab_refiner.audio import HOP, RATE, AudioConfig, extract_features, segment_frames
from tab_refiner.research_audio import short_window_frames

FILES = {
    "02": ("69b8701ea9a81428a6346e0d3d4b9b85", "848f984b17b261a65585e25fba977a33"),
    "03": ("28141f17e46399553c52f5ed27bc10e2", "721ec50f570892f9cfa88fb1e22a6113"),
    "04": ("6fe2f6f915953e8ae28b8a84a7677d0f", "87426719ac4353d73e1af09970c31eb1"),
    "05": ("3435348c2b6702524dade471be70e4eb", "c5c2fd376031177e87a3eb4ad12d220c"),
    "07": ("77f752ab3e7a5c606a21ac7b0df4fa1c", "e693844f4b46fd3831c7c4ee0a2c3aa8"),
    "08": ("a59f373c00b8a327b37ce28f6601404c", "513e00c522d53adac0ed9966a5b4c8cd"),
    "09": ("593aec1394a905a0c8b255a847f54139", "9f08cae003c6c3d9dc745c2e319496d4"),
    "10": ("123818ef1020102252192d9e7a231e07", "8cbf70e1b086f4a8fe5cac79572635ae"),
    "11": ("4bbaecaaa3e58bef6bb15a6cd0979fe2", "f392b5bba5f3b99866bba91cb4d35a9a"),
}
MODES = ("baseline", "short", "adaptive", "conservative")
METRICS = ("pitch_onset", "pitch_onset_offset")


def match_indices(predicted, truth, *, offset=False):
    """Maximum valid cardinality first; minimum total onset distance second."""
    if not predicted or not truth:
        return set()
    invalid = (min(len(truth), len(predicted)) + 1) * 50001
    costs = np.full((len(truth), len(predicted)), invalid, dtype=np.float64)
    for i, target in enumerate(truth):
        for j, observation in enumerate(predicted):
            delta = abs(target["onset_us"] - observation["onset_us"])
            if delta > 50000 or abs(target["midi"] - observation["midi"]) > 0.5:
                continue
            if offset and abs(target["offset_us"] - observation["offset_us"]) > max(
                50000, 0.2 * (target["offset_us"] - target["onset_us"])
            ):
                continue
            costs[i, j] = delta
    rows, cols = linear_sum_assignment(costs)
    return {int(i) for i, j in zip(rows, cols) if costs[i, j] < invalid}


def overlap_flags(truth):
    return [
        any(
            i != j and min(a["offset_us"], b["offset_us"])
            - max(a["onset_us"], b["onset_us"]) > 10000
            for j, b in enumerate(truth)
        )
        for i, a in enumerate(truth)
    ]


def rates(tp, predicted, reference):
    return {
        "tp": tp,
        "precision": tp / predicted if predicted else None,
        "recall": tp / reference if reference else None,
        "f1": 2 * tp / (predicted + reference) if predicted + reference else None,
    }


def score(predicted, truth):
    matches = match_indices(predicted, truth)
    flags = overlap_flags(truth)
    strata = {}
    for name, flag in (("isolated", False), ("overlapping", True)):
        members = {i for i, value in enumerate(flags) if value == flag}
        strata[name] = {"reference": len(members), "tp": len(members & matches)}
    return {
        "reference": len(truth), "predicted": len(predicted),
        "pitch_onset": rates(len(matches), len(predicted), len(truth)),
        "pitch_onset_offset": rates(len(match_indices(predicted, truth, offset=True)),
                                    len(predicted), len(truth)),
        "strata": strata,
    }


def evaluate_track(identifier):
    wav_hash, jams_hash = FILES[identifier]
    audio = fetch(identifier + ".wav", wav_hash)
    annotations = fetch(identifier + ".jams", jams_hash)
    samples, truth = pcm(audio), read_notes(json.loads(annotations))
    config = AudioConfig(profile="mono-clean")
    baseline = extract_features(samples, config)
    short_frames = short_window_frames(samples, config, baseline)
    short = segment_frames(short_frames, np.asarray(baseline["flux"]), 0, HOP / RATE * 1e6)
    adaptive, _ = adaptive_observations(samples, config, baseline, short_frames=short_frames)
    conservative, _ = adaptive_observations(
        samples, config, baseline, conservative=True, short_frames=short_frames
    )
    return {
        "id": identifier, "audio_sha256": hashlib.sha256(audio).hexdigest(),
        "annotation_sha256": hashlib.sha256(annotations).hexdigest(),
        **{mode: score(predicted, truth) for mode, predicted in zip(
            MODES, (baseline["observations"], short, adaptive, conservative)
        )},
    }


def summarize(rows):
    result = {}
    for mode in MODES:
        predicted = sum(r[mode]["predicted"] for r in rows)
        reference = sum(r[mode]["reference"] for r in rows)
        result[mode] = {"predicted": predicted, "reference": reference}
        for key in METRICS:
            result[mode][key] = rates(sum(r[mode][key]["tp"] for r in rows), predicted, reference)
        strata = {}
        for key in ("isolated", "overlapping"):
            ref = sum(r[mode]["strata"][key]["reference"] for r in rows)
            tp = sum(r[mode]["strata"][key]["tp"] for r in rows)
            strata[key] = {"reference": ref, "tp": tp, "recall": tp / ref if ref else None}
        result[mode]["strata"] = strata
    return result


def paired(rows, mode, baseline, metric):
    differences = np.asarray([r[mode][metric]["f1"] - r[baseline][metric]["f1"] for r in rows])
    rng = np.random.default_rng(61501)
    draws = rng.integers(0, len(rows), (10000, len(rows)))

    def micro(name):
        numerator = np.asarray([2 * r[name][metric]["tp"] for r in rows])
        denominator = np.asarray([r[name]["reference"] + r[name]["predicted"] for r in rows])
        return numerator[draws].sum(axis=1) / denominator[draws].sum(axis=1)

    bounds = np.percentile(micro(mode) - micro(baseline), [2.5, 97.5])
    return {
        "wins": int((differences > 1e-12).sum()), "ties": int((abs(differences) <= 1e-12).sum()),
        "losses": int((differences < -1e-12).sum()), "worst_track_delta": float(differences.min()),
        "bootstrap95": bounds.tolist(),
    }


def aggregate(rows):
    if sorted(r["id"] for r in rows) != sorted(FILES):
        raise ValueError("expected all nine frozen track IDs exactly once")
    rows = sorted(rows, key=lambda r: r["id"])
    totals = summarize(rows)
    comparisons = {}
    for name, mode, baseline in (("r1", "short", "baseline"), ("r2", "adaptive", "short")):
        comparisons[name] = {}
        for key in METRICS:
            comparisons[name][key] = {
                "delta": totals[mode][key]["f1"] - totals[baseline][key]["f1"],
                **paired(rows, mode, baseline, key),
            }
    r1, r2 = comparisons["r1"], comparisons["r2"]
    short_pass = (
        all(r1[key]["delta"] > 0 for key in METRICS)
        and r1["pitch_onset"]["wins"] >= 5
        and r1["pitch_onset"]["worst_track_delta"] >= -0.05
    )
    adaptive_pass = (
        all(r2[key]["delta"] >= 0 for key in METRICS)
        and any(r2[key]["delta"] >= 0.01 for key in METRICS)
        and r2["pitch_onset"]["worst_track_delta"] >= -0.05
    )
    return {
        "dataset": "EGSet12 v1 track-level holdout", "source_revision": "6b5fafab9f193c5fbb302f98ecc797600dcf26c1",
        "evaluated_commit": os.getenv("GITHUB_SHA"), "rows": rows, "totals": totals,
        "comparisons": comparisons, "gates": {"r1_candidate": short_pass, "r2_preference": adaptive_pass},
        "scope": "same performer/instrument, no draft or video; not independent domain",
        "production_promoted": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--tracks", nargs="+", choices=sorted(FILES))
    group.add_argument("--collect", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.tracks:
        rows = []
        for identifier in args.tracks:
            row = evaluate_track(identifier)
            rows.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
        result = rows
    else:
        rows = [r for path in sorted(args.collect.rglob("tracks.json"))
                for r in json.loads(path.read_text(encoding="utf8"))]
        result = aggregate(rows)
        print(json.dumps({k: v for k, v in result.items() if k != "rows"}, allow_nan=False))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
