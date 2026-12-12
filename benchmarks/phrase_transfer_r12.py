"""Frozen R11 transfer to disjoint tracks from the same six players."""

import argparse
import json
from pathlib import Path
from random import Random

from benchmarks.phrase_dataset_r11 import RATES, load_clips, verified_archives
from benchmarks.phrase_reconstruction_r11 import MODES, evaluate, summarize


def paired_interval(rows, control):
    tracks = sorted({r["track"] for r in rows})
    if not tracks:
        return None
    differences = [
        sum(r["counts"]["margin"]["wrong_captured"] - r["counts"][control]["wrong_captured"]
            for r in rows if r["track"] == track)
        for track in tracks
    ]
    rng = Random(61901)
    draws = sorted(sum(rng.choices(differences, k=len(tracks))) for _ in range(10000))
    return [draws[249], draws[9749]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = verified_archives(args.dataset)
    clips, roster = load_clips(args.dataset, offset=2)
    rows = evaluate(clips)
    total = summarize(rows)
    by_rate = {str(rate): summarize([r for r in rows if r["corruption"] == rate]) for rate in RATES}
    players = sorted({r["player"] for r in rows})
    notes = sum(len(truth) for _, _, truth in clips)
    modes = total["modes"]
    checks = {
        "coverage": notes >= 100 and len(players) >= 4 and total["wrong"] >= 20,
        "equal_budget": all(
            counts["reviewed"] == row["budget"]
            for row in rows for counts in row["counts"].values()
        ),
        "better_than_both": all(modes["margin"]["wrong_captured"] > modes[m]["wrong_captured"] for m in MODES[:2]),
        "no_rate_loss_vs_chronological": all(
            s["modes"]["margin"]["wrong_captured"] >= s["modes"]["chronological"]["wrong_captured"]
            for s in by_rate.values()
        ),
    }
    report = {
        "protocol": "phrase-transfer-r12", "scope": "track-level holdout, same GuitarSet players and equipment",
        "frozen_r11": "3238018a087e18eb251d75e9d5ab05a77f36060d",
        "archive_provenance": provenance, "roster": roster, "players": players, "unique_notes": notes,
        "clips": len(clips), "total": total, "by_rate": by_rate,
        "by_player": {p: summarize([r for r in rows if r["player"] == p]) for p in players},
        "paired_track_bootstrap_delta_95": {control: paired_interval(rows, control) for control in MODES[:2]},
        "gate": {"passed": all(checks.values()), "checks": checks},
        "rows": rows, "production_promoted": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("rows", "roster")}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
