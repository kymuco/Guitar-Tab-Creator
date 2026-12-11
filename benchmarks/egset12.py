"""External real-audio baseline on a fixed three-recording EGSet12 subset."""

import argparse
import hashlib
import io
import json
from math import gcd, isfinite
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from benchmarks.audio_baseline import matched_count
from tab_refiner.audio import ALGORITHM, AudioConfig, extract_features

RECORD = "https://zenodo.org/records/11406378/files/"
FILES = {
    "01": ("2eb739c5fb73e6327bb47267afe3eddf", "083c7dae8e6556c20b9a2d762e2c977f"),
    "06": ("9f7ead382f373259b466ccd1884ed173", "5ababdcf7741400dc93768334f6c899d"),
    "12": ("e1ee73508f37d5c28c69877a588665d2", "21217bda094eb8f29edfd1ed2f23ba45"),
}


def fetch(name, expected_md5):
    with urlopen(RECORD + name + "?download=1", timeout=90) as response:
        raw = response.read(20_000_001)
    if len(raw) > 20_000_000 or hashlib.md5(raw, usedforsecurity=False).hexdigest() != expected_md5:
        raise ValueError(f"size or official checksum mismatch: {name}")
    return raw


def read_notes(document):
    notes = []
    for ann in document["annotations"]:
        if ann["namespace"] != "note_midi":
            continue
        for datum in ann["data"]:
            pitch = datum["value"]
            if isinstance(pitch, bool) or not isinstance(pitch, (int, float)):
                raise ValueError("unexpected note_midi value")
            start, duration = datum["time"], datum["duration"]
            if not all(isfinite(x) for x in (pitch, start, duration)) or start < 0 or duration <= 0:
                raise ValueError("invalid annotated note")
            notes.append({"midi": pitch, "onset_us": round(start * 1e6),
                          "offset_us": round((start + duration) * 1e6)})
    if not notes:
        raise ValueError(f"no note_midi annotations: {[a['namespace'] for a in document['annotations']]}")
    return sorted(notes, key=lambda n: n["onset_us"])


def pcm(raw):
    rate, data = wavfile.read(io.BytesIO(raw))
    if data.dtype.kind == "i":
        samples = data.astype(np.float32) / (2 ** (8 * data.dtype.itemsize - 1))
    elif data.dtype.kind == "u" and data.dtype.itemsize == 1:
        samples = (data.astype(np.float32) - 128) / 128
    elif data.dtype.kind == "f":
        samples = data.astype(np.float32)
    else:
        raise ValueError("unsupported PCM format")
    divisor = gcd(rate, 44100)
    return resample_poly(samples, 44100 // divisor, rate // divisor, axis=0).astype(np.float32)


def metrics(predicted, truth):
    result = {"predicted": len(predicted), "reference": len(truth)}
    for key, pitch, offset in (("onset", False, False), ("pitch_onset", True, False),
                               ("pitch_onset_offset", True, True)):
        tp = int(matched_count(predicted, truth, pitch=pitch, offset=offset))
        result[key] = {"tp": tp, "precision": tp / len(predicted) if predicted else None,
                       "recall": tp / len(truth), "f1": 2 * tp / (len(predicted) + len(truth))}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = []
    for identifier, (wav_hash, jams_hash) in FILES.items():
        audio = fetch(identifier + ".wav", wav_hash)
        labels = fetch(identifier + ".jams", jams_hash)
        truth = read_notes(json.loads(labels))
        features = extract_features(pcm(audio), AudioConfig(profile="mono-clean"))
        rows.append({"id": identifier, "audio_sha256": hashlib.sha256(audio).hexdigest(),
                     "annotation_sha256": hashlib.sha256(labels).hexdigest(),
                     "metrics": metrics(features["observations"], truth)})
        print(json.dumps(rows[-1], allow_nan=False), flush=True)
    report = {"dataset": "EGSet12 v1, Zenodo 11406378", "algorithm": ALGORITHM,
              "scope": "real external audio-only baseline; all notes including polyphony; no video or draft",
              "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
