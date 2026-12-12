"""Frozen D3a track transfer, no changes to the acoustic algorithm."""

import argparse
import json
from pathlib import Path
from random import Random

from benchmarks.draft_recognition_d3a import MODES, development_tracks, evaluate
from benchmarks.draft_free_d0 import summarize
from benchmarks.phrase_dataset_r11 import PLAYERS, choose_tracks, verified_archives


def holdout_tracks(ids):
    excluded = set(development_tracks(ids))
    return choose_tracks([name for name in ids if name not in excluded])


def paired_interval(rows):
    rng = Random(62012)

    def f1(sample, mode):
        return 2 * sum(r[mode]["matched"] for r in sample) / sum(
            r[mode]["predictions"] + r[mode]["references"] for r in sample
        )

    draws = []
    for _ in range(10000):
        sample = rng.choices(rows, k=len(rows))
        draws.append(f1(sample, "short") - f1(sample, "baseline"))
    draws.sort()
    return [draws[249], draws[9749]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = verified_archives(args.dataset)
    rows = evaluate(args.dataset, select_tracks=holdout_tracks)
    totals = {mode: summarize(rows, mode) for mode in MODES}
    players = sorted({r["player"] for r in rows})
    by_player = {
        p: {mode: summarize([r for r in rows if r["player"] == p], mode) for mode in MODES}
        for p in players
    }
    baseline, short = totals["baseline"], totals["short"]
    checks = {
        "coverage": len(rows) == 12 and players == list(PLAYERS) and baseline["references"] >= 100,
        "f1_gain": short["f1"] - baseline["f1"] >= 0.02,
        "precision_noninferior": short["precision"] is not None and short["precision"] >= baseline["precision"],
        "isolated_recall_noninferior": short["isolated_recall"] >= baseline["isolated_recall"],
        "player_noninferior": all(
            value["short"]["f1"] >= value["baseline"]["f1"] - 0.03 for value in by_player.values()
        ),
    }
    report = {
        "protocol": "draft-recognition-d3b", "scope": "disjoint tracks, same GuitarSet players and equipment",
        "frozen_d3a": "611cb4f40bd49027feca08d321fab24a1b68b0c8",
        "archive_provenance": provenance, "roster": [r["track"] for r in rows],
        "tracks": len(rows), "players": players, "totals": totals, "by_player": by_player,
        "paired_track_bootstrap_f1_delta_95": paired_interval(rows),
        "diagnostics": {
            mode: {key: sum(r["diagnostics"][mode][key] for r in rows)
                   for key in ("pitch_onset_100ms", "onset_only_50ms")} for mode in MODES
        },
        "gate": {"passed": all(checks.values()), "checks": checks},
        "absolute_product_target": {
            "precision": short["precision"] is not None and short["precision"] >= 0.80,
            "isolated_recall": short["isolated_recall"] >= 0.70,
        },
        "rows": rows, "production_promoted": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    main()
