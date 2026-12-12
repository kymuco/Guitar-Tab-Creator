"""R11: equal-budget review prioritization on the unchanged 6.10 engine."""

import argparse
import json
from math import ceil, isclose
from pathlib import Path
from threading import Event

from benchmarks.phrase_dataset_r11 import RATES, SEED, load_clips, make_draft, verified_archives
from tab_refiner.alignment import align_sequence, compare_draft, draft_groups
from tab_refiner.audio import AudioConfig, extract_features
from tab_refiner.research_phrase import mapping_costs

MODES = ("chronological", "periodicity", "margin")


def rank_proposals(state, features, config, end):
    """No reference annotation or true label is available to this selector."""
    cancel = Event()
    groups = draft_groups(state, 0, end, "order")
    observations = features["observations"]
    costs = mapping_costs(groups, observations, state, config, cancel)
    path, cost = align_sequence(groups, observations, state, config, cancel)
    result = compare_draft(state, features, config, 0, end, cancel)
    if not isclose(cost, result["alignment"]["cost"], abs_tol=1e-8):
        raise ValueError("production alignment cost mismatch")
    selected = {i: tuple(js) for i, js in path if i is not None}
    by_id = {}
    for i, group in enumerate(groups):
        mapping = selected[i]
        if not isclose(costs[i][mapping], cost, abs_tol=1e-8) or not isclose(
            min(costs[i].values()), cost, abs_tol=1e-8
        ):
            raise ValueError("min-marginal and production optimum mismatch")
        alternatives = [(c, js) for js, c in costs[i].items() if js != mapping]
        alternative = min(alternatives, default=None)
        by_id[group["id"]] = {
            "observation_ids": [observations[j]["id"] for j in mapping],
            "margin": max(0.0, alternative[0] - cost) if alternative else None,
            "alternative_indices": list(alternative[1]) if alternative else None,
            "periodicity": min((observations[j]["periodicity"] for j in mapping), default=None),
        }
    matches = {row["event_id"]: row for row in result["matches"]}
    rows = []
    for proposal in result["proposals"]:
        if proposal["kind"] != "pitch" or not proposal["actionable"]:
            continue
        event_id = proposal["event_id"]
        row = by_id[event_id]
        if row["observation_ids"] != matches[event_id]["observation_ids"] or row["margin"] is None:
            raise ValueError("proposal mapping mismatch")
        rows.append({
            **row, "event_id": event_id, "target_midi": proposal["target_midi"],
            "time_us": proposal["time_us"], "pitch_status": proposal["pitch_status"],
        })
    return rows


def evaluate(clips):
    config = AudioConfig(profile="mono-clean", alignment="order")
    rows = []
    for i, (meta, samples, truth) in enumerate(clips):
        features = extract_features(samples, config)
        end = round(len(samples) / 44100 * 1e6)
        for rate in RATES:
            state, labels = make_draft(truth, SEED + i, rate)
            proposals = rank_proposals(state, features, config, end)
            budget = ceil(len(proposals) / 4)
            ranked = {
                "chronological": sorted(proposals, key=lambda p: (p["time_us"], p["event_id"])),
                "periodicity": sorted(proposals, key=lambda p: (p["periodicity"], p["time_us"], p["event_id"])),
                "margin": sorted(proposals, key=lambda p: (p["margin"], p["time_us"], p["event_id"])),
            }
            # Reference data is used only after all rankings are fixed.
            wrong = {p["event_id"] for p in proposals if p["target_midi"] != labels[p["event_id"]]["target"]}
            for p in proposals:
                index = int(p["event_id"].removeprefix("event-"))
                p["wrong"] = p["event_id"] in wrong
                p["onset_error_over_50ms"] = abs(
                    p["time_us"] - (truth[index]["onset_us"] - meta["range_us"][0])
                ) > 50000
            counts = {}
            for mode, ordered in ranked.items():
                chosen = ordered[:budget]
                captured = sum(p["event_id"] in wrong for p in chosen)
                counts[mode] = {
                    "reviewed": len(chosen), "wrong_captured": captured,
                    "correct_flagged": len(chosen) - captured,
                }
            rows.append({
                **meta, "corruption": rate, "notes": len(truth), "actionable": len(proposals),
                "wrong": len(wrong), "budget": budget, "counts": counts, "proposals": proposals,
            })
        print(json.dumps({"clip": meta["id"], "notes": len(truth)}), flush=True)
    return rows


def summarize(rows):
    return {
        "wrong": sum(r["wrong"] for r in rows),
        "actionable": sum(r["actionable"] for r in rows),
        "budget": sum(r["budget"] for r in rows),
        "modes": {
            mode: {k: sum(r["counts"][mode][k] for r in rows)
                   for k in ("reviewed", "wrong_captured", "correct_flagged")}
            for mode in MODES
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = verified_archives(args.dataset)
    clips, roster = load_clips(args.dataset)
    rows = evaluate(clips)
    total = summarize(rows)
    by_rate = {str(rate): summarize([r for r in rows if r["corruption"] == rate]) for rate in RATES}
    players = sorted({r["player"] for r in rows})
    notes = sum(len(truth) for _, _, truth in clips)
    modes = total["modes"]
    checks = {
        "coverage": notes >= 100 and len(players) >= 4 and total["wrong"] >= 20,
        "equal_budget": all(x["reviewed"] == total["budget"] for x in modes.values()),
        "better_than_both": all(modes["margin"]["wrong_captured"] > modes[m]["wrong_captured"] for m in MODES[:2]),
        "no_rate_loss_vs_chronological": all(
            s["modes"]["margin"]["wrong_captured"] >= s["modes"]["chronological"]["wrong_captured"]
            for s in by_rate.values()
        ),
    }
    report = {
        "protocol": "phrase-reconstruction-r11", "scope": "reused GuitarSet development subset",
        "archive_provenance": provenance, "roster": roster, "players": players, "unique_notes": notes,
        "clips": len(clips), "total": total, "by_rate": by_rate,
        "by_player": {p: summarize([r for r in rows if r["player"] == p]) for p in players},
        "gate": {"passed": all(checks.values()), "checks": checks},
        "rows": rows, "production_promoted": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("rows", "roster")}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
