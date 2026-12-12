"""Frozen D3a short-window comparison using full GuitarSet recordings."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from benchmarks.draft_free_d0 import counts, match, summarize
from benchmarks.phrase_dataset_r11 import (
    TUNING,
    checked_read,
    choose_tracks,
    members,
    pcm,
    read_notes,
    verified_archives,
)
from tab_refiner.audio import AudioConfig, extract_features
from tab_refiner.research_audio import short_window_observations
from tab_refiner.research_draft_free import candidates

MODES = ("baseline", "short")


def development_tracks(ids):
    return choose_tracks(ids) + choose_tracks(ids, offset=2)


def evaluate(root, *, select_tracks=development_tracks):
    rows = []
    config = AudioConfig(profile="mono-clean", alignment="order")
    with ZipFile(root / "annotation.zip") as annotations, ZipFile(root / "audio_mono-mic.zip") as audio:
        ann_members = members(annotations, ".jams")
        aud_members = members(audio, "_mic.wav")
        roster = select_tracks(list(ann_members))
        for identifier in roster:
            raw = checked_read(audio, aud_members[identifier])
            samples = pcm(raw)
            start = perf_counter()
            features = extract_features(samples, config)
            baseline_seconds = perf_counter() - start
            start = perf_counter()
            short = short_window_observations(samples, config, features)
            short_seconds = perf_counter() - start
            predictions = {}
            unplayable = {}
            for mode, observations in (("baseline", features["observations"]), ("short", short)):
                items = candidates(observations, TUNING, 24, 0)
                predictions[mode] = [n for n in items if n["midi"] is not None]
                unplayable[mode] = len(items) - len(predictions[mode])
            labels = checked_read(annotations, ann_members[identifier])
            truth = read_notes(json.loads(labels))
            isolated = {
                i for i, a in enumerate(truth)
                if not any(i != j and min(a["offset_us"], b["offset_us"]) >
                           max(a["onset_us"], b["onset_us"]) for j, b in enumerate(truth))
            }
            row = {
                "track": identifier, "player": identifier[:2],
                "audio_sha256": hashlib.sha256(raw).hexdigest(),
                "annotation_sha256": hashlib.sha256(labels).hexdigest(),
                "baseline_seconds": baseline_seconds, "short_incremental_seconds": short_seconds,
                "unplayable": unplayable, "diagnostics": {},
            }
            for mode, notes in predictions.items():
                row[mode] = counts(notes, truth, isolated)
                row["diagnostics"][mode] = {
                    "pitch_onset_100ms": len(match(notes, truth, tolerance_us=100000)),
                    "onset_only_50ms": len(match(notes, truth, pitch_sensitive=False)),
                }
            rows.append(row)
            print(json.dumps(row), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = verified_archives(args.dataset)
    rows = evaluate(args.dataset)
    totals = {mode: summarize(rows, mode) for mode in MODES}
    players = sorted({r["player"] for r in rows})
    by_player = {
        p: {mode: summarize([r for r in rows if r["player"] == p], mode) for mode in MODES}
        for p in players
    }
    baseline, short = totals["baseline"], totals["short"]
    expected = {"predictions": 1746, "references": 1615, "matched": 860,
                "isolated_matched": 623, "overlapping_matched": 237}
    checks = {
        "baseline_reproduced": all(baseline[k] == v for k, v in expected.items()),
        "f1_gain": short["f1"] - baseline["f1"] >= 0.02,
        "precision_noninferior": short["precision"] is not None and short["precision"] >= baseline["precision"],
        "isolated_recall_noninferior": short["isolated_recall"] >= baseline["isolated_recall"],
        "player_noninferior": all(
            value["short"]["f1"] >= value["baseline"]["f1"] - 0.03 for value in by_player.values()
        ),
    }
    report = {
        "protocol": "draft-recognition-d3a", "scope": "reused full GuitarSet development tracks",
        "archive_provenance": provenance, "tracks": len(rows), "players": players, "totals": totals,
        "by_player": by_player,
        "diagnostics": {
            mode: {key: sum(r["diagnostics"][mode][key] for r in rows)
                   for key in ("pitch_onset_100ms", "onset_only_50ms")} for mode in MODES
        },
        "timing_seconds": {
            key: sum(r[key] for r in rows) for key in ("baseline_seconds", "short_incremental_seconds")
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
