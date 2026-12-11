"""Paired actual candidate-model experiment; no truth is supplied to reweighting."""

import argparse
import json
from pathlib import Path
from random import Random
from threading import Event

from benchmarks.joint_inference import score
from tab_refiner.evidence_reliability import ALGORITHM, reweight_segment
from tab_refiner.fusion import candidate_states
from tab_refiner.joint_inference import exact_paths

SEEDS = (61301, 61302, 61303)
TUNING = (64, 59, 55, 50, 45, 40)


def cases():
    state = {
        "selected_track": 0, "fret_count": 24,
        "score": {"tracks": [{"index": 0, "tuning": TUNING, "capo": 0}]},
    }
    for seed in SEEDS:
        rng = Random(seed)
        truth, groups = [], []
        for _ in range(80):
            midi = rng.randrange(55, 72)
            pairs = [(i, midi - m) for i, m in enumerate(TUNING, 1) if 0 <= midi - m <= 24]
            string, fret = rng.choice(pairs)
            truth.append({"midi": midi, "string": string, "fret": fret})
            draft_midi = midi + 12 if rng.random() < 0.5 else midi
            ds, df = rng.choice([
                (i, draft_midi - m) for i, m in enumerate(TUNING, 1) if 0 <= draft_midi - m <= 24
            ])
            group = {"base_midi": draft_midi, "string": ds, "fret": df, "locked_fields": []}
            group["members"] = [group.copy()]
            groups.append(group)
        for audio in ("correct_strong", "octave_wrong_strong", "octave_wrong_weak"):
            p = 0.3 if audio.endswith("weak") else 0.95
            for video in ("absent", "correct", "wrong", "intermittent"):
                segments = []
                for i, (label, group) in enumerate(zip(truth, groups)):
                    midi, fret = label["midi"], label["fret"]
                    heard = midi if audio == "correct_strong" else midi + 12
                    observation = {
                        "midi": heard, "periodicity": p,
                        "alternatives": [midi, midi + 12],
                    }
                    wrong = video == "wrong" or (video == "intermittent" and i % 4 >= 2)
                    center = (fret + 12) % 25 if wrong else fret
                    visual = {"weight": 0.0} if video == "absent" else {
                        "weight": 1.0, "min_fret": max(0, center - 1), "max_fret": min(24, center + 1),
                    }
                    segments.append({
                        "onset_us": i * 150000, "audio_periodicity": p,
                        "candidates": candidate_states(state, group, observation, visual),
                    })
                yield seed, audio, video, {"segments": segments, "truth": truth}


def evaluate():
    rows = []
    for seed, audio, video, case in cases():
        raw = case["segments"]
        adjusted = [reweight_segment(s) for s in raw]
        baseline = score(case, exact_paths(raw, Event()))
        adaptive_case = {**case, "segments": adjusted}
        adaptive = score(adaptive_case, exact_paths(adjusted, Event()))
        # Costs cannot be compared across different objectives.
        baseline.pop("cost")
        adaptive.pop("cost")
        row = {
            "seed": seed, "audio": audio, "video": video,
            "fixed": baseline, "adaptive": adaptive,
            "discounted": sum(s["reliability_audit"]["visual_multiplier"] < 1 for s in adjusted),
        }
        if baseline["truth_in_candidates"] != adaptive["truth_in_candidates"]:
            raise AssertionError("candidate support changed")
        if (audio.endswith("weak") or video == "absent") and baseline != adaptive:
            raise AssertionError("unexpected change on control condition")
        rows.append(row)
    totals = []
    for audio in ("correct_strong", "octave_wrong_strong", "octave_wrong_weak"):
        for video in ("absent", "correct", "wrong", "intermittent"):
            group = [r for r in rows if r["audio"] == audio and r["video"] == video]
            totals.append({
                "audio": audio, "video": video, "discounted": sum(r["discounted"] for r in group),
                **{mode: {k: sum(r[mode][k] for r in group) for k in group[0][mode]}
                   for mode in ("fixed", "adaptive")},
            })
    return {"algorithm": ALGORITHM, "seeds": SEEDS, "rows": rows, "totals": totals,
            "scope": "synthetic aligned candidate model; oracle hand range, not real video",
            "production_promoted": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = evaluate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps(report["totals"], allow_nan=False))


if __name__ == "__main__":
    main()
