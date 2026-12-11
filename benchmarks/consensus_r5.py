"""R5: paired correction filters and reference-only diagnostic attribution."""

import argparse
import json
from copy import deepcopy
from pathlib import Path
from threading import Event

from benchmarks.draft_correction_r4 import (
    RATES,
    SEED,
    make_draft,
    paired_features,
    playable,
    real_clips,
    score_proposals,
)
from benchmarks.research_audio import generated
from tab_refiner.alignment import compare_draft
from tab_refiner.audio import AudioConfig
from tab_refiner.research_consensus import consensus_review, strong_review, unique_matches

MODES = ("baseline", "short", "strong", "consensus")


def diagnostics(result, labels, truth, crop_start):
    targets = {f"event-{i}": note for i, note in enumerate(truth)}
    matches = unique_matches(result)
    counts = {"wrong_shared_or_missing": 0, "wrong_onset_mismatch": 0, "wrong_onset_consistent": 0}
    for p in result["proposals"]:
        if p["kind"] != "pitch" or not p["actionable"]:
            continue
        event = p["event_id"]
        if p["target_midi"] == labels[event]["target"]:
            continue
        match = matches.get(event)
        if match is None or match["observation_ids"] != p["observation_ids"]:
            key = "wrong_shared_or_missing"
        elif abs(match["onset_us"] - (targets[event]["onset_us"] - crop_start)) > 50000:
            key = "wrong_onset_mismatch"
        else:
            key = "wrong_onset_consistent"
        counts[key] += 1
    return counts


def evaluate(clips):
    rows = []
    config = AudioConfig(profile="mono-clean", alignment="order")
    for i, (metadata, samples, truth) in enumerate(clips):
        features = paired_features(samples, config)
        end = round(len(samples) / 44100 * 1e6)
        crop_start = metadata.get("range_us", [0])[0]
        for rate in RATES:
            state, labels = make_draft(truth, SEED + i, rate)
            base, short = [
                compare_draft(deepcopy(state), features[name], config, 0, end, Event())
                for name in ("baseline", "short")
            ]
            results = (base, short, strong_review(base), consensus_review(base, short))
            row = {**metadata, "corruption": rate, "seed": SEED + i}
            for mode, result in zip(MODES, results):
                counts = score_proposals(result, labels)
                counts.update(diagnostics(result, labels, truth, crop_start))
                if sum(counts[k] for k in (
                    "wrong_shared_or_missing", "wrong_onset_mismatch", "wrong_onset_consistent"
                )) != counts["actionable"] - counts["correct"]:
                    raise AssertionError("wrong proposal accounting mismatch")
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
    new = [totals[str(rate)]["consensus"] for rate in RATES]
    checks = {
        "fewer_remaining_errors": sum(x["wrong_after_accept_all"] for x in new[1:])
        < sum(x["wrong_after_accept_all"] for x in base[1:]),
        "no_extra_clean_harm": all(a["harm_clean"] <= b["harm_clean"] for a, b in zip(new, base)),
        "harm_reduction_30pct": sum(x["harm_clean"] for x in new) <= 0.7 * sum(x["harm_clean"] for x in base),
        "recall_loss_at_most_10pp": all(
            a["repair_recall"] >= b["repair_recall"] - 0.10 for a, b in zip(new[1:], base[1:])
        ),
        "no_extra_strong_false": all(a["strong_false"] <= b["strong_false"] for a, b in zip(new, base)),
    }
    return {"evaluable": True, "passed": all(checks.values()), "checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    synthetic = evaluate(({"id": identifier}, samples, truth) for identifier, samples, truth in generated()
                         if all(playable(n) for n in truth))
    real = evaluate(real_clips())
    totals = summarize(real)
    report = {
        "protocol": "consensus-r5", "real": real, "synthetic": synthetic,
        "real_totals": totals, "synthetic_totals": summarize(synthetic),
        "development_gate": gate(real, totals), "production_promoted": False,
        "scope": "reused R4 development crops; two correlated estimators; hypothetical acceptance",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("real", "synthetic")}, allow_nan=False),
          flush=True)


if __name__ == "__main__":
    main()
