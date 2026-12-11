"""R8: wrong-event anchor stress test with leave-one-out diagnostics."""

import argparse
import json
from copy import deepcopy
from pathlib import Path
from threading import Event

from benchmarks.anchor_guided_r7 import make_anchors
from benchmarks.draft_correction_r4 import RATES, SEED, make_draft, playable, real_clips
from benchmarks.full_phrase_r6 import measure
from benchmarks.research_audio import generated
from tab_refiner.alignment import compare_draft
from tab_refiner.audio import AudioConfig, extract_features
from tab_refiner.domain import validate_anchors
from tab_refiner.research_anchor_check import diagnose_anchors

MODES = ("exact", "noisy", "previous_note", "next_note")
STATUS = ("conflict", "supported", "unknown")


def scenario(truth, crop_start, mode, seed):
    anchors = make_anchors(truth, crop_start, 4, noise_us=40000 if mode == "noisy" else 0, seed=seed)
    wrong = mode in ("previous_note", "next_note")
    if wrong:
        index = anchors[1]["beat"]["num"]
        offset = -1 if mode == "previous_note" else 1
        anchors[1]["time_us"] = truth[index + offset]["onset_us"] - crop_start
    return anchors, {1} if wrong else set()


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
            for mode in MODES:
                anchors, wrong = scenario(truth, crop_start, mode, 61601 + i)
                draft = deepcopy(state)
                invalid = False
                try:
                    draft["anchors"] = validate_anchors(anchors)
                except ValueError:
                    invalid = True
                if invalid:
                    result = {"proposals": [], "matches": []}
                    statuses = [{"anchor_index": k, "status": "unknown", "delta_us": None}
                                for k in range(len(anchors))]
                else:
                    result = compare_draft(draft, features, config, 0, end, Event())
                    statuses = diagnose_anchors(draft, features, config, 0, end, Event())
                counts = measure(result, labels, truth, crop_start)
                counts["invalid_anchor_sets"] = int(invalid)
                for key in STATUS:
                    counts["wrong_" + key] = sum(
                        s["status"] == key and s["anchor_index"] in wrong for s in statuses
                    )
                    counts["correct_" + key] = sum(
                        s["status"] == key and s["anchor_index"] not in wrong for s in statuses
                    )
                counts["wrong_anchors"] = len(wrong)
                counts["correct_anchors"] = len(anchors) - len(wrong)
                assert sum(counts["wrong_" + k] for k in STATUS) == counts["wrong_anchors"]
                assert sum(counts["correct_" + k] for k in STATUS) == counts["correct_anchors"]
                row[mode] = counts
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
                counts["detection_recall"] = (
                    counts["wrong_conflict"] / counts["wrong_anchors"] if counts["wrong_anchors"] else None
                )
                counts["false_alarm_rate"] = counts["correct_conflict"] / counts["correct_anchors"]
                counts["strong_false"] = counts["strong_actionable"] - counts["strong_correct"]
            group[mode] = counts
        totals[str(rate)] = group
    return totals


def gate(rows, totals):
    if len({r["track"] for r in rows}) < 2 or sum(
        r["exact"]["events"] for r in rows if r["corruption"] == 0
    ) < 40:
        return {"evaluable": False, "passed": False}
    wrong = [totals[str(rate)][mode] for rate in RATES for mode in ("previous_note", "next_note")]
    clean = [totals[str(rate)][mode] for rate in RATES for mode in ("exact", "noisy")]
    recall = sum(x["wrong_conflict"] for x in wrong) / sum(x["wrong_anchors"] for x in wrong)
    false_alarm = sum(x["correct_conflict"] for x in clean) / sum(x["correct_anchors"] for x in clean)
    return {
        "evaluable": True, "passed": recall >= 0.60 and false_alarm <= 0.10,
        "detection_recall": recall, "false_alarm_rate": false_alarm,
        "wrong_anchors": sum(x["wrong_anchors"] for x in wrong),
        "clean_anchors": sum(x["correct_anchors"] for x in clean),
        "wrong_unknown": sum(x["wrong_unknown"] for x in wrong),
    }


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
        "protocol": "anchor-reliability-r8", "real": real, "synthetic": synthetic,
        "real_totals": totals, "synthetic_totals": summarize(synthetic),
        "development_gate": gate(real, totals), "production_promoted": False,
        "scope": "reused R4/R7 crops; simulated adjacent wrong notes; diagnostic only",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("real", "synthetic")}, allow_nan=False),
          flush=True)


if __name__ == "__main__":
    main()
