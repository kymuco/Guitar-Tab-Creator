"""R7: quantify sparse anchor benefit using unchanged production alignment."""

import argparse
import json
from copy import deepcopy
from pathlib import Path
from random import Random
from threading import Event

from benchmarks.draft_correction_r4 import RATES, SEED, make_draft, playable, real_clips
from benchmarks.full_phrase_r6 import measure
from benchmarks.research_audio import generated
from tab_refiner.alignment import compare_draft
from tab_refiner.audio import AudioConfig, extract_features
from tab_refiner.domain import validate_anchors

MODES = {
    "baseline": (0, 0), "two_exact": (2, 0), "four_exact": (4, 0),
    "two_noisy": (2, 40000), "four_noisy": (4, 40000),
}


def make_anchors(truth, crop_start, count, *, noise_us=0, seed=61601):
    if count not in (0, 2, 4) or count > len(truth) or noise_us < 0:
        raise ValueError("invalid anchor count or noise")
    if count == 0:
        return []
    rng = Random(seed)
    indices = [round(i * (len(truth) - 1) / (count - 1)) for i in range(count)]
    anchors = [
        {"beat": {"num": i, "den": 1},
         "time_us": max(0, truth[i]["onset_us"] - crop_start + rng.randint(-noise_us, noise_us))}
        for i in indices
    ]
    return validate_anchors(anchors)


def evaluate(clips):
    config = AudioConfig(profile="mono-clean", alignment="order")
    rows = []
    for i, (metadata, samples, truth) in enumerate(clips):
        features = extract_features(samples, config)
        end = round(len(samples) / 44100 * 1e6)
        crop_start = metadata.get("range_us", [0])[0]
        for rate in RATES:
            state, labels = make_draft(truth, SEED + i, rate)
            row = {**metadata, "corruption": rate, "seed": SEED + i}
            for name, (count, noise) in MODES.items():
                draft = deepcopy(state)
                invalid = False
                try:
                    draft["anchors"] = make_anchors(
                        truth, crop_start, count, noise_us=noise, seed=61601 + i
                    )
                except ValueError:
                    invalid = True
                if invalid:
                    result = {"proposals": [], "matches": []}
                    group_count = 0
                else:
                    result = compare_draft(draft, features, config, 0, end, Event())
                    group_count = result["alignment"]["draft_groups"]
                counts = measure(result, labels, truth, crop_start)
                counts.update(
                    anchor_count=len(draft["anchors"]),
                    invalid_anchor_sets=int(invalid),
                    dropped_draft_groups=len(truth) - group_count,
                    unmatched_events=len(truth) - counts["matched"],
                )
                row[name] = counts
            rows.append(row)
        print(json.dumps({"clip": metadata["id"], "notes": len(truth)}), flush=True)
    return rows


def summarize(rows):
    totals = {}
    for rate in RATES:
        subset = [r for r in rows if r["corruption"] == rate]
        group = {}
        for mode in MODES:
            counts = {key: sum(r[mode][key] for r in subset) for key in subset[0][mode]} if subset else {}
            if counts:
                counts["precision"] = counts["correct"] / counts["actionable"] if counts["actionable"] else None
                counts["repair_recall"] = counts["correct"] / counts["wrong_before"] if counts["wrong_before"] else None
                counts["strong_false"] = counts["strong_actionable"] - counts["strong_correct"]
            group[mode] = counts
        totals[str(rate)] = group
    return totals


def gate(rows, totals):
    if len({r["track"] for r in rows}) < 2 or sum(
        r["baseline"]["events"] for r in rows if r["corruption"] == 0
    ) < 40:
        return {"evaluable": False, "passed": False}
    base = [totals[str(rate)]["baseline"] for rate in RATES]
    new = [totals[str(rate)]["two_noisy"] for rate in RATES]
    checks = {
        "fewer_remaining_errors": sum(x["wrong_after_accept_all"] for x in new[1:])
        < sum(x["wrong_after_accept_all"] for x in base[1:]),
        "no_extra_clean_harm": all(a["harm_clean"] <= b["harm_clean"] for a, b in zip(new, base)),
        "no_extra_strong_false": all(a["strong_false"] <= b["strong_false"] for a, b in zip(new, base)),
        "recall_loss_at_most_2pp": all(
            a["repair_recall"] >= b["repair_recall"] - 0.02 for a, b in zip(new[1:], base[1:])
        ),
        "no_invalid_or_dropped": all(
            x["invalid_anchor_sets"] == x["dropped_draft_groups"] == 0 for x in new
        ),
    }
    return {"evaluable": True, "passed": all(checks.values()), "checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    synthetic = evaluate(
        ({"id": identifier}, samples, truth) for identifier, samples, truth in generated()
        if all(playable(n) for n in truth)
    )
    real = evaluate(real_clips())
    totals = summarize(real)
    report = {
        "protocol": "anchor-guided-r7", "real": real, "synthetic": synthetic,
        "real_totals": totals, "synthetic_totals": summarize(synthetic),
        "development_gate": gate(real, totals), "production_promoted": False,
        "scope": "simulated manual anchors with correct event identity; reused development crops",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("real", "synthetic")}, allow_nan=False),
          flush=True)


if __name__ == "__main__":
    main()
