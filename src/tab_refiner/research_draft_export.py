"""Experimental local WAV-to-GP draft; never modifies an existing project."""

import argparse
import base64
import json
import os
import subprocess
import tempfile
import wave
from itertools import pairwise
from pathlib import Path
from threading import Event

import numpy as np

from .audio import AudioConfig, extract_features
from .gp import NODE, ROOT, import_gp
from .research_audio import ALGORITHM as SHORT_ALGORITHM
from .research_audio import short_window_observations
from .research_draft_free import candidates
from .research_draft_rhythm import suggest_grids

MAX_TICKS = 1920


def make_grid(items, tuning, fret_count, capo, bpm, origin_us):
    """Build a provisional monophonic grid with every exclusion explicit."""
    candidates([], tuning, fret_count, capo)
    if type(bpm) is not int or not 40 <= bpm <= 240:
        raise ValueError("tempo must be an integer in 40..240 BPM")
    if type(origin_us) is not int or not 0 <= origin_us <= 120_000_000:
        raise ValueError("invalid grid origin")
    tick_us = 15_000_000 / bpm
    notes, issues = [], []
    used = set()
    for item in sorted(items, key=lambda n: (n["onset_us"], n["source_id"])):
        identity = item["source_id"]
        if identity in used:
            raise ValueError("repeated observation identity")
        used.add(identity)
        if not item["fingerings"] or item["midi"] is None:
            issues.append({"source_id": identity, "reason": "unplayable_pitch"})
            continue
        start = round((item["onset_us"] - origin_us) / tick_us)
        end = max(start + 1, round((item["offset_us"] - origin_us) / tick_us))
        if item["onset_us"] < origin_us or end > MAX_TICKS:
            issues.append({"source_id": identity, "reason": "outside_grid"})
            continue
        fingering = min(item["fingerings"], key=lambda f: (f["fret"], f["string"]))
        notes.append({
            **item, "start_tick": start, "end_tick": end, "fingering": dict(fingering),
            "fingering_confirmed": False, "duration_shortened": False,
        })
    for first, second in pairwise(notes):
        if first["start_tick"] == second["start_tick"]:
            for note in (first, second):
                issues.append({"source_id": note["source_id"], "reason": "attack_collision"})
        elif first["end_tick"] > second["start_tick"]:
            first["end_tick"] = second["start_tick"]
            first["duration_shortened"] = True
    for note in notes:
        note["onset_error_us"] = round(origin_us + note["start_tick"] * tick_us - note["onset_us"])
        note["offset_error_us"] = round(origin_us + note["end_tick"] * tick_us - note["offset_us"])
    bars = (max((n["end_tick"] for n in notes), default=0) + 15) // 16
    return {
        "schema": "draft-export-d1.v1", "provisional": True,
        "tuning": list(tuning), "fret_count": fret_count, "capo": capo, "bpm": bpm,
        "origin_us": origin_us, "bars": bars, "notes": notes, "issues": issues,
        "observations": items, "exportable": bool(notes) and not issues,
        "rhythm": "user-specified 4/4, sixteenth grid",
        "fingering_policy": "lowest relative fret, then highest string; unconfirmed",
    }


def render_gp(report):
    """Create GP through the existing semantic round-trip gate and verify attacks."""
    if report.get("schema") != "draft-export-d1.v1" or report.get("exportable") is not True:
        raise ValueError("unresolved draft; GP export refused")
    payload = {
        key: report[key] for key in ("tuning", "fret_count", "capo", "bpm", "bars")
    }
    payload["notes"] = [
        {key: n[key] for key in ("midi", "start_tick", "end_tick", "fingering")}
        for n in report["notes"]
    ]
    completed = subprocess.run(
        [NODE, str(ROOT / "scripts/research-draft-export.mjs")],
        input=json.dumps(payload).encode(), capture_output=True, timeout=30, cwd=ROOT, check=False,
    )
    response = json.loads(completed.stdout)
    if completed.returncode or not response.get("ok"):
        raise ValueError(response.get("error", "draft GP adapter failed"))
    data = base64.b64decode(response["data"], validate=True)
    score = import_gp(data)
    expected = [
        (tick, n["midi"], n["fingering"]["string"], n["fingering"]["fret"], tick != n["start_tick"])
        for n in report["notes"] for tick in range(n["start_tick"], n["end_tick"])
    ]
    actual = [
        (4 * n["beat_position"]["num"] / n["beat_position"]["den"], n["base_midi"],
         n["string"], n["fret"], n["tie"]) for n in score["events"]
    ]
    if actual != expected or score["diagnostics"] or score["bar_count"] != report["bars"]:
        raise ValueError("GP reimport differs from provisional grid")
    return {"data": response["data"], "score_verified": True}


def read_wav(path):
    """Bounded PCM input, intentionally no decoder expansion or resampling."""
    with wave.open(str(path), "rb") as source:
        count = source.getnframes()
        if (
            source.getnchannels() != 1 or source.getsampwidth() != 2 or source.getframerate() != 44100
            or source.getcomptype() != "NONE" or not 4410 <= count <= 44100 * 120
        ):
            raise ValueError("require mono 44.1kHz PCM16 WAV, 0.1..120 seconds")
        raw = source.readframes(count)
    if len(raw) != count * 2:
        raise ValueError("truncated WAV")
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768


def publish_new(path, data):
    """Publish only to a new path; collisions and symlinks cannot overwrite."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--bpm", type=int)
    mode.add_argument("--suggest-grid", action="store_true")
    parser.add_argument("--recognizer", choices=("baseline", "short"), default="baseline")
    parser.add_argument("--origin-us", type=int, default=0)
    parser.add_argument("--tuning", default="64,59,55,50,45,40")
    parser.add_argument("--frets", type=int, default=24)
    parser.add_argument("--capo", type=int, default=0)
    args = parser.parse_args()
    try:
        if args.suggest_grid and args.output is not None:
            raise ValueError("grid suggestion does not accept an output path")
        if not args.suggest_grid and (args.output is None or args.output.suffix.lower() != ".gp"):
            raise ValueError("output must be a new .gp file")
        tuning = [int(p) for p in args.tuning.split(",")]
        samples = read_wav(args.wav)
        config = AudioConfig(profile="mono-clean")
        features = extract_features(samples, config, cancel=Event())
        observations = features["observations"]
        recognizer = features["algorithm"]
        if args.recognizer == "short":
            observations = short_window_observations(samples, config, features)
            recognizer = SHORT_ALGORITHM
        items = candidates(observations, tuning, args.frets, args.capo)
        if args.suggest_grid:
            report = suggest_grids(sorted(n["onset_us"] for n in items if n["midi"] is not None))
            print(json.dumps({**report, "recognizer": recognizer}, indent=2, allow_nan=False))
            return 0
        report = make_grid(items, tuning, args.frets, args.capo, args.bpm, args.origin_us)
        report["recognizer"] = recognizer
        if not report["exportable"]:
            print(json.dumps(report, indent=2, allow_nan=False))
            return 2
        rendered = render_gp(report)
        publish_new(args.output, base64.b64decode(rendered["data"], validate=True))
        print(json.dumps({**report, "gp_roundtrip_verified": True}, indent=2, allow_nan=False))
        return 0
    except (ValueError, OSError, wave.Error, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
