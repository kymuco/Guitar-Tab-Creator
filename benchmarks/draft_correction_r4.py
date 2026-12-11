"""R4: actual draft comparison with paired original and short-window audio."""

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from random import Random
from threading import Event

import numpy as np

from benchmarks.egset12 import fetch, pcm, read_notes
from benchmarks.heldout_r3 import FILES
from benchmarks.research_audio import generated
from tab_refiner.alignment import compare_draft
from tab_refiner.audio import HOP, RATE, AudioConfig, extract_features, segment_frames
from tab_refiner.research_audio import short_window_frames

TUNING = (64, 59, 55, 50, 45, 40)
RATES = (0.0, 0.25, 0.5)
MODES = ("baseline", "short")
SEED = 61521


def playable(note):
    return 40 <= round(note["midi"]) <= 88


def make_draft(truth, seed, rate):
    if not 0 <= rate <= 1 or not all(playable(n) for n in truth):
        raise ValueError("unsupported draft inputs")
    rng = Random(seed)
    corrupt = set(rng.sample(range(len(truth)), int(len(truth) * rate)))
    events, ids, labels = [], {}, {}
    for i, note in enumerate(truth):
        target = round(note["midi"])
        pitch = target
        if i in corrupt:
            pitch += rng.choice([d for d in (-2, -1, 1, 2, 12, -12) if 40 <= pitch + d <= 88])
        string = next(s for s, m in enumerate(TUNING, 1) if 0 <= pitch - m <= 24)
        address, event_id = f"0/0/0/0/{i}/0", f"event-{i}"
        ids[address] = event_id
        labels[event_id] = {"before": pitch, "target": target}
        events.append({
            "address": address, "track": 0, "bar": 0, "voice": 0, "beat_index": i,
            "beat_position": {"num": i, "den": 1}, "duration_beats": {"num": 1, "den": 1},
            "base_midi": pitch, "string": string, "fret": pitch - TUNING[string - 1],
            "bend_points": [], "slide_out": 0, "vibrato": 0,
            "tie_origin": None, "tie_destination": None, "slide_target": None,
        })
    state = {
        "score": {"events": events, "tracks": [{"index": 0, "tuning": list(TUNING), "capo": 0}],
                  "tempo": [{"beat": 0, "bpm": 120}], "diagnostics": []},
        "event_ids": ids, "selected_track": 0, "fret_count": 24,
        "timing": {}, "locks": {}, "anchors": [],
    }
    return state, labels


def score_proposals(result, labels):
    wrong = sum(x["before"] != x["target"] for x in labels.values())
    counts = {
        "events": len(labels), "wrong_before": wrong, "clean_before": len(labels) - wrong,
        "actionable": 0, "correct": 0, "harm_clean": 0, "wrong_to_wrong": 0,
        "strong_actionable": 0, "strong_correct": 0, "blocked_pitch": 0,
    }
    seen = set()
    for p in result["proposals"]:
        if p["kind"] != "pitch":
            continue
        if not p["actionable"]:
            counts["blocked_pitch"] += 1
            continue
        event_id = p["event_id"]
        if event_id in seen or event_id not in labels:
            raise ValueError("invalid actionable event identity")
        seen.add(event_id)
        label = labels[event_id]
        if p["target_midi"] == label["before"]:
            raise ValueError("pitch correction cannot be a no-op")
        correct = p["target_midi"] == label["target"]
        clean = label["before"] == label["target"]
        counts["actionable"] += 1
        counts["correct"] += int(correct)
        counts["harm_clean"] += int(not correct and clean)
        counts["wrong_to_wrong"] += int(not correct and not clean)
        if p["pitch_status"] == "strong_audio":
            counts["strong_actionable"] += 1
            counts["strong_correct"] += int(correct)
    counts["wrong_after_accept_all"] = wrong - counts["correct"] + counts["harm_clean"]
    return counts


def excerpts(truth):
    """Select strict isolated runs; no reference pitch or timestamp enters inference."""
    valid = [
        playable(a) and not any(
            i != j and min(a["offset_us"], b["offset_us"]) > max(a["onset_us"], b["onset_us"])
            for j, b in enumerate(truth)
        )
        for i, a in enumerate(truth)
    ]
    runs, start = [], None
    for i, ok in enumerate([*valid, False]):
        if ok and start is None:
            start = i
        elif not ok and start is not None:
            if i - start >= 8:
                runs.append((start, min(i, start + 32)))
            start = None
    return sorted(sorted(runs, key=lambda r: (-(r[1] - r[0]), r[0]))[:2])


def real_clips():
    for identifier, (wav_hash, jams_hash) in FILES.items():
        audio = fetch(identifier + ".wav", wav_hash)
        labels = fetch(identifier + ".jams", jams_hash)
        samples, truth = pcm(audio), read_notes(json.loads(labels))
        for i, j in excerpts(truth):
            notes = truth[i:j]
            first, last = notes[0]["onset_us"], notes[-1]["offset_us"]
            left = max(0, first - 150000, max((n["offset_us"] for n in truth[:i]), default=0))
            right = min(last + 150000, truth[j]["onset_us"] if j < len(truth) else last + 150000)
            cut = samples[round(left * 0.0441):round(right * 0.0441)]
            yield {
                "id": f"{identifier}-{i}-{j}", "track": identifier, "range_us": [left, right],
                "audio_sha256": hashlib.sha256(audio).hexdigest(),
                "annotation_sha256": hashlib.sha256(labels).hexdigest(),
            }, cut, notes


def paired_features(samples, config):
    baseline = extract_features(samples, config)
    frames = short_window_frames(samples, config, baseline)
    short_observations = segment_frames(frames, np.asarray(baseline["flux"]), 0, HOP / RATE * 1e6)
    short = {
        **baseline,
        "algorithm": "short-yin-r1-shared-long-harmonic",
        "frames": [
            {**frame, "time_us": old["time_us"], "harmonic_midi": old["harmonic_midi"]}
            for frame, old in zip(frames, baseline["frames"])
        ],
        "observations": short_observations,
    }
    return {"baseline": baseline, "short": short}


def evaluate(clips):
    rows = []
    config = AudioConfig(profile="mono-clean", alignment="order")
    for i, (metadata, samples, truth) in enumerate(clips):
        features = paired_features(samples, config)
        end = round(len(samples) / 44100 * 1e6)
        for rate in RATES:
            state, labels = make_draft(truth, SEED + i, rate)
            row = {**metadata, "corruption": rate, "seed": SEED + i}
            for name in MODES:
                result = compare_draft(deepcopy(state), features[name], config, 0, end, Event())
                row[name] = score_proposals(result, labels)
                row[name]["matched"] = len(result["matches"])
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


def gate(real_rows, totals):
    enough = (
        len({r["track"] for r in real_rows}) >= 2
        and sum(r["baseline"]["events"] for r in real_rows if r["corruption"] == 0) >= 40
    )
    if not enough:
        return {"evaluable": False, "passed": False}
    levels = {}
    for rate in RATES:
        base, short = (totals[str(rate)][mode] for mode in MODES)
        checks = {
            "no_extra_clean_harm": short["harm_clean"] <= base["harm_clean"],
            "no_extra_strong_false": short["strong_false"] <= base["strong_false"],
        }
        if rate:
            checks.update(
                repair_recall=short["repair_recall"] >= base["repair_recall"],
                precision=short["precision"] is not None and (
                    base["precision"] is None or short["precision"] >= base["precision"] - 0.02
                ),
                fewer_remaining_errors=short["wrong_after_accept_all"] < base["wrong_after_accept_all"],
            )
        levels[str(rate)] = checks
    return {"evaluable": True, "passed": all(all(c.values()) for c in levels.values()), "levels": levels}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    synthetic = evaluate(({"id": identifier}, samples, truth) for identifier, samples, truth in generated()
                         if all(playable(n) for n in truth))
    real = evaluate(real_clips())
    totals = summarize(real)
    report = {
        "protocol": "draft-correction-r4", "real": real, "synthetic": synthetic,
        "real_totals": totals, "synthetic_totals": summarize(synthetic),
        "development_gate": gate(real, totals), "production_promoted": False,
        "scope": "oracle monophonic crops, artificial pitch corruption, hypothetical acceptance",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("real", "synthetic")}, allow_nan=False),
          flush=True)


if __name__ == "__main__":
    main()
