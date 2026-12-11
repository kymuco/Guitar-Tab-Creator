"""Paired search-only experiment, plus external annotation scoring contract."""

import argparse
import hashlib
import json
from pathlib import Path
from random import Random
from threading import Event
from time import perf_counter

from tab_refiner.fusion import search_paths
from tab_refiner.joint_inference import ALGORITHM, exact_paths

SEEDS = (61211, 61212, 61213)
TUNING = (64, 59, 55, 50, 45, 40)


def synthetic_cases():
    """Candidate-lattice fixtures, not audio or real performance data."""
    for seed in SEEDS:
        rng = Random(seed)
        for condition in ("no_visual", "correct_range", "wrong_range"):
            segments, truth = [], []
            for i in range(80):
                midi = rng.randrange(55, 78)
                pairs = [(s, midi - m) for s, m in enumerate(TUNING, 1) if 0 <= midi - m <= 24]
                string, fret = rng.choice(pairs)
                truth.append({"midi": midi, "string": string, "fret": fret})
                candidates = []
                for alternative in (midi, midi - 12, midi + 12):
                    for s, m in enumerate(TUNING, 1):
                        f = alternative - m
                        if not 0 <= f <= 24:
                            continue
                        audio = abs(alternative - midi) / 12 * 0.4 + rng.random() * 0.35
                        center = fret if condition == "correct_range" else (fret + 12) % 25
                        visual = 0 if condition == "no_visual" or f == 0 else min(1, abs(f - center) / 6)
                        candidates.append({"kind": "note", "midi": alternative, "string": s,
                                           "fret": f, "cost": audio + visual})
                candidates.append({"kind": "unknown", "cost": 1.25})
                candidates.append({"kind": "noise", "cost": 1.6})
                segments.append({"onset_us": i * 150000, "candidates": candidates})
            yield {"id": f"{seed}-{condition}", "segments": segments, "truth": truth}


def score(case, paths):
    segments, truth = case["segments"], case["truth"]
    if not segments or len(segments) != len(truth):
        raise ValueError("expected one truth label per nonempty lattice segment")
    predicted = [
        s["candidates"][step["candidate_index"]] for s, step in zip(segments, paths[0]["steps"])
    ]
    keys = ("midi", "string", "fret")
    correct = sum(all(p.get(k) == t[k] for k in keys) for p, t in zip(predicted, truth))
    pitch = sum(p.get("midi") == t["midi"] for p, t in zip(predicted, truth))
    covered = sum(p["kind"] == "note" for p in predicted)
    available = sum(any(all(c.get(k) == t[k] for k in keys) for c in s["candidates"])
                    for s, t in zip(segments, truth))
    return {"cost": paths[0]["cost"], "events": len(truth), "exact_pairs": correct,
            "pitch_correct": pitch, "answered": covered, "truth_in_candidates": available}


def evaluate(cases):
    results = []
    for case in cases:
        segments = case["segments"]
        row = {"id": case["id"]}
        for name, engine in (("beam24", search_paths), ("exact", exact_paths)):
            started = perf_counter()
            paths = engine(segments, Event())
            row[name] = {**score(case, paths), "seconds": perf_counter() - started}
        gap = row["beam24"]["cost"] - row["exact"]["cost"]
        if gap < -1e-9:
            raise AssertionError("exact solver cost exceeds beam cost")
        row["objective_gap"] = gap
        results.append(row)
    if not results:
        raise ValueError("no cases")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, help="external JSON list of aligned candidate-lattice cases")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = {"kind": "synthetic-development", "seeds": SEEDS}
    cases = synthetic_cases()
    if args.cases:
        raw = args.cases.read_bytes()
        cases = json.loads(raw)
        source = {"kind": "external-user-supplied", "sha256": hashlib.sha256(raw).hexdigest()}
    results = evaluate(cases)
    report = {"algorithm": ALGORITHM, "source": source, "rows": results,
              "scope": "conditional on aligned events; not end-to-end transcription or calibrated confidence",
              "production_promoted": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
