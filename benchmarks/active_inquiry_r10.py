"""R10: test equal-budget active timing inquiry against uniform anchors."""

import argparse
import json
from copy import deepcopy
from pathlib import Path
from random import Random
from threading import Event

from benchmarks.draft_correction_r4 import RATES, SEED, make_draft, paired_features
from benchmarks.full_phrase_r6 import measure
from benchmarks.independent_transfer_r9 import load_clips, verified_archives
from tab_refiner.alignment import compare_draft
from tab_refiner.audio import AudioConfig
from tab_refiner.domain import validate_anchors
from tab_refiner.research_inquiry import choose_question

MODES = ("endpoints", "uniform", "active")


def run_mode(state, features, config, end, mode, answer):
    draft = deepcopy(state)
    ids = tuple(draft["event_ids"][e["address"]] for e in draft["score"]["events"])
    asked, accepted, rejected = [], set(), 0

    def ask(index):
        nonlocal rejected
        if index in asked:
            raise ValueError("repeated question")
        asked.append(index)
        candidate = {"beat": {"num": index, "den": 1}, "time_us": answer(index)}
        try:
            anchors = validate_anchors([*draft["anchors"], candidate])
        except ValueError:
            rejected += 1
            return
        draft["anchors"] = anchors
        accepted.add(index)

    def analyze(view):
        return compare_draft(draft, features[view], config, 0, end, Event())

    ask(0)
    ask(len(ids) - 1)
    if mode == "uniform":
        for index in (round((len(ids) - 1) / 3), round(2 * (len(ids) - 1) / 3)):
            ask(index)
    elif mode == "active" and len(accepted) == 2:
        for _ in range(2):
            baseline, short = analyze("baseline"), analyze("short")
            # Exclude rejected questions too; never ask the same event twice.
            index = choose_question(ids, set(asked), baseline["matches"], short["matches"])
            if index is None:
                break
            ask(index)
    result = analyze("baseline")
    return result, {
        "attempts": len(asked), "accepted": len(accepted), "rejected": rejected,
        "dropped_groups": len(ids) - result["alignment"]["draft_groups"],
    }, asked


def evaluate(clips):
    rows = []
    config = AudioConfig(profile="mono-clean", alignment="order")
    for i, (meta, samples, truth) in enumerate(clips):
        features = paired_features(samples, config)
        end = round(len(samples) / 44100 * 1e6)
        crop_start = meta["range_us"][0]
        rng = Random(61701 + i)
        noise = [rng.randint(-40000, 40000) for _ in truth]

        def answer(index, truth=truth, crop_start=crop_start, noise=noise):
            return max(0, truth[index]["onset_us"] - crop_start + noise[index])

        for rate in RATES:
            draft, labels = make_draft(truth, SEED + i, rate)
            row = {**meta, "corruption": rate, "modes": {}, "selected_indices": {}}
            for mode in MODES:
                result, diagnostics, indices = run_mode(draft, features, config, end, mode, answer)
                row["modes"][mode] = {**measure(result, labels, truth, crop_start), **diagnostics}
                row["selected_indices"][mode] = indices
            rows.append(row)
        print(json.dumps({"clip": meta["id"], "notes": len(truth)}), flush=True)
    return rows


def summarize(rows):
    totals = {}
    for rate in RATES:
        subset = [r for r in rows if r["corruption"] == rate]
        if not subset:
            continue
        totals[str(rate)] = {}
        for mode in MODES:
            counts = {k: sum(r["modes"][mode][k] for r in subset) for k in subset[0]["modes"][mode]}
            counts["strong_false"] = counts["strong_actionable"] - counts["strong_correct"]
            counts["repair_recall"] = counts["correct"] / counts["wrong_before"] if counts["wrong_before"] else None
            totals[str(rate)][mode] = counts
    return totals


def gate(rows, totals):
    n = sum(r["modes"]["uniform"]["events"] for r in rows if r["corruption"] == 0)
    if n < 100 or len({r["player"] for r in rows}) < 4:
        return {"evaluable": False, "passed": False}
    uniform = [totals[str(rate)]["uniform"] for rate in RATES]
    active = [totals[str(rate)]["active"] for rate in RATES]
    checks = {
        "equal_budget": all(a["attempts"] == b["attempts"] for a, b in zip(active, uniform)),
        "no_rejected_or_dropped": all(a["rejected"] == a["dropped_groups"] == 0 for a in active),
        "fewer_remaining": sum(a["wrong_after_accept_all"] for a in active[1:])
        < sum(b["wrong_after_accept_all"] for b in uniform[1:]),
        "no_extra_harm": all(a["harm_clean"] <= b["harm_clean"] for a, b in zip(active, uniform)),
        "no_extra_strong_false": all(a["strong_false"] <= b["strong_false"] for a, b in zip(active, uniform)),
        "recall_noninferior": all(
            a["repair_recall"] >= b["repair_recall"] - 0.02 for a, b in zip(active[1:], uniform[1:])
        ),
    }
    return {"evaluable": True, "passed": all(checks.values()), "checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = verified_archives(args.dataset)
    clips, roster = load_clips(args.dataset)
    rows = evaluate(clips)
    totals = summarize(rows)
    report = {
        "protocol": "active-inquiry-r10", "scope": "reused R9 development subset; simulated correct-identity answers",
        "archive_provenance": provenance, "roster": roster,
        "players": sorted({r["player"] for r in rows}),
        "unique_notes": sum(len(truth) for _, _, truth in clips), "clips": len(clips),
        "gate": gate(rows, totals), "totals": totals,
        "by_player": {p: summarize([r for r in rows if r["player"] == p]) for p in sorted({r["player"] for r in rows})},
        "rows": rows, "production_promoted": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("rows", "roster", "by_player")}, allow_nan=False),
          flush=True)


if __name__ == "__main__":
    main()
