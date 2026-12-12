"""D3c exercises the actual CLI and GP file publication."""

import json
import subprocess
import sys
import wave

import numpy as np

from tab_refiner.gp import import_gp


def test_short_recognizer_wav_to_gp_and_no_overwrite(tmp_path):
    source, target = tmp_path / "recording.wav", tmp_path / "draft.gp"
    rate = 44100
    samples = np.zeros(rate * 2, dtype=np.float32)
    for i, pitch in enumerate([64, 67, 69]):
        t = np.arange(round(rate * 0.35)) / rate
        start = round(rate * (0.125 + 0.5 * i))
        samples[start:start + len(t)] = 0.5 * np.sin(2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) * t)
    with wave.open(str(source), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes((samples * 32767).astype("<i2").tobytes())
    original = source.read_bytes()
    command = [sys.executable, "-m", "tab_refiner.research_draft_export", str(source), str(target),
               "--bpm", "120", "--recognizer", "short"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["recognizer"] == "short-window-yin-r1"
    assert report["gp_roundtrip_verified"] is True
    data = target.read_bytes()
    score = import_gp(data)
    assert [n["base_midi"] for n in score["events"] if not n["tie"]] == [64, 67, 69]
    assert source.read_bytes() == original
    repeat = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)
    assert repeat.returncode != 0
    assert target.read_bytes() == data and source.read_bytes() == original
    suggestion = subprocess.run(
        [sys.executable, "-m", "tab_refiner.research_draft_export", str(source),
         "--suggest-grid", "--recognizer", "short"],
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert suggestion.returncode == 0, suggestion.stderr
    grid = json.loads(suggestion.stdout)
    assert grid["recognizer"] == "short-window-yin-r1"
    assert grid["selected_bpm"] is None
    assert sorted(p.name for p in tmp_path.iterdir()) == ["draft.gp", "recording.wav"]
