"""Frozen independent-dataset transfer of existing R6, R7 and R8 evaluations."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from benchmarks import anchor_guided_r7 as r7
from benchmarks import anchor_reliability_r8 as r8
from benchmarks import full_phrase_r6 as r6
from benchmarks.draft_correction_r4 import RATES, excerpts
from benchmarks.egset12 import pcm, read_notes

PLAYERS = tuple(f"{i:02d}" for i in range(6))
ARCHIVES = {
    "annotation.zip": "b39b78e63d3446f2e54ddb7a54df9b10",
    "audio_mono-mic.zip": "275966d6610ac34999b58426beb119c3",
}
MAX_MEMBER = 20_000_000


def choose_tracks(ids):
    """Select by filename only; fail if the fixed roster is incomplete."""
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate track ID")
    selected = []
    for player in PLAYERS:
        candidates = sorted(i for i in ids if i.startswith(player + "_") and i.endswith("_solo"))
        if len(candidates) < 2:
            raise ValueError(f"missing solo tracks for {player}")
        selected.extend(candidates[:2])
    return selected


def members(archive, suffix):
    result = {}
    for info in archive.infolist():
        name = Path(info.filename).name
        if not info.is_dir() and name.endswith(suffix):
            identifier = name.removesuffix(suffix)
            if identifier in result:
                raise ValueError("duplicate archive member ID")
            result[identifier] = info
    return result


def checked_read(archive, member):
    if member.file_size > MAX_MEMBER:
        raise ValueError("member exceeds size bound")
    return archive.read(member)


def verified_archives(root):
    provenance = {}
    for name, expected in ARCHIVES.items():
        md5 = hashlib.md5(usedforsecurity=False)
        sha = hashlib.sha256()
        with (root / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                md5.update(chunk)
                sha.update(chunk)
        if md5.hexdigest() != expected:
            raise ValueError(f"official archive checksum mismatch: {name}")
        provenance[name] = {"md5": expected, "sha256": sha.hexdigest()}
    return provenance


def load_clips(root):
    clips, roster = [], []
    with ZipFile(root / "annotation.zip") as annotations, ZipFile(root / "audio_mono-mic.zip") as audio:
        annotation_members = members(annotations, ".jams")
        audio_members = members(audio, "_mic.wav")
        for identifier in choose_tracks(list(annotation_members)):
            labels = checked_read(annotations, annotation_members[identifier])
            raw = checked_read(audio, audio_members[identifier])
            truth = read_notes(json.loads(labels))
            samples = pcm(raw)
            metadata = {
                "track": identifier, "player": identifier[:2],
                "audio_sha256": hashlib.sha256(raw).hexdigest(),
                "annotation_sha256": hashlib.sha256(labels).hexdigest(),
            }
            runs = excerpts(truth)
            roster.append({**metadata, "total_notes": len(truth), "selected_runs": len(runs)})
            for i, j in runs:
                notes = truth[i:j]
                first, last = notes[0]["onset_us"], notes[-1]["offset_us"]
                left = max(0, first - 150000, max((n["offset_us"] for n in truth[:i]), default=0))
                right = min(last + 150000, truth[j]["onset_us"] if j < len(truth) else last + 150000)
                cut = samples[round(left * 0.0441):round(right * 0.0441)]
                if not len(cut):
                    raise ValueError("empty selected excerpt")
                clips.append(({**metadata, "id": f"{identifier}-{i}-{j}", "range_us": [left, right]},
                              cut.copy(), notes))
    return clips, roster


def global_gate(totals):
    base = [totals[str(rate)]["baseline"] for rate in RATES]
    new = [totals[str(rate)]["global_baseline"] for rate in RATES]
    checks = {
        "fewer_remaining_errors": sum(x["wrong_after_accept_all"] for x in new[1:])
        < sum(x["wrong_after_accept_all"] for x in base[1:]),
        "no_extra_clean_harm": all(a["harm_clean"] <= b["harm_clean"] for a, b in zip(new, base)),
        "no_extra_strong_false": all(a["strong_false"] <= b["strong_false"] for a, b in zip(new, base)),
        "recall_loss_at_most_2pp": all(
            a["repair_recall"] >= b["repair_recall"] - 0.02 for a, b in zip(new[1:], base[1:])
        ),
    }
    return {"passed": all(checks.values()), "checks": checks}


def evaluate(clips, roster, provenance):
    players = sorted({metadata["player"] for metadata, _, _ in clips})
    events = sum(len(truth) for _, _, truth in clips)
    enough = len(players) >= 4 and events >= 100
    report = {
        "protocol": "independent-transfer-r9", "dataset": "GuitarSet 1.1.0 (Zenodo 3371780)",
        "archive_provenance": provenance, "roster": roster, "players": players,
        "clips": len(clips), "unique_reference_events": events, "coverage_sufficient": enough,
        "production_promoted": False,
        "scope": "acoustic mono-mic; oracle-selected isolated excerpts; synthetic draft and anchor errors",
        "results": {},
    }
    if not clips:
        return report
    for name, experiment in (("r6", r6), ("r7", r7), ("r8", r8)):
        print(f"Starting frozen {name} evaluation", flush=True)
        rows = experiment.evaluate(clips)
        totals = experiment.summarize(rows)
        if enough:
            gate = global_gate(totals) if name == "r6" else experiment.gate(rows, totals)
        else:
            gate = {"evaluable": False, "passed": False, "reason": "insufficient player/note coverage"}
        report["results"][name] = {
            "gate": gate, "totals": totals, "rows": rows,
            "by_player": {
                player: experiment.summarize([r for r in rows if r["player"] == player])
                for player in players
            },
        }
        print(json.dumps({"experiment": name, "gate": gate, "totals": totals}, allow_nan=False), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = verified_archives(args.dataset)
    clips, roster = load_clips(args.dataset)
    print(json.dumps({"roster": roster, "clips": len(clips)}, allow_nan=False), flush=True)
    report = evaluate(clips, roster, provenance)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({
        "protocol": report["protocol"], "players": report["players"], "clips": report["clips"],
        "unique_reference_events": report["unique_reference_events"],
        "coverage_sufficient": report["coverage_sufficient"],
        "gates": {name: result["gate"] for name, result in report["results"].items()},
    }, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
