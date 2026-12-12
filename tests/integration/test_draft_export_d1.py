"""Draft-free export: real adapter, explicit grid, no existing GP input."""

import base64
from threading import Event

import numpy as np
import pytest

from tab_refiner.audio import AudioConfig, extract_features, segment_frames
from tab_refiner.gp import import_gp
from tab_refiner.research_draft_free import candidates
from tab_refiner.research_draft_export import make_grid, render_gp

TUNING = [64, 59, 55, 50, 45, 40]


def observation(identifier, midi, onset, offset):
    return {
        "id": identifier, "midi": midi, "onset_us": onset, "offset_us": offset,
        "periodicity": 0.99, "spread_cents": 10.0, "frames": 15, "alternatives": [],
    }


def test_flux_peak_after_short_segment_must_not_be_used_as_onset():
    frames = [
        {"midi": 64.0 if i < 5 else None, "periodicity": 0.99, "rms": 0.1,
         "candidates": [{"midi": 64.0, "score": 0.9}]} for i in range(12)
    ]
    flux = np.zeros(12)
    flux[7] = 2.0
    result = segment_frames(frames, flux, 0, 10000)
    assert len(result) == 1
    assert result[0]["onset_us"] == 0
    assert result[0]["offset_us"] == 50000
    assert candidates(result, TUNING, 24, 0)[0]["midi"] == 64


def test_grid_preserves_gaps_repeated_attacks_and_cross_bar_ties():
    items = candidates([
        observation("a", 64.0, 250000, 750000),
        observation("b", 64.0, 1875000, 2250000),
        observation("c", 67.0, 2500000, 2750000),
    ], TUNING, 24, 0)
    result = make_grid(items, TUNING, 24, 0, 120, 0)
    assert result["exportable"]
    assert [n["start_tick"] for n in result["notes"]] == [2, 15, 20]
    assert [n["end_tick"] for n in result["notes"]] == [6, 18, 22]
    assert result["bars"] == 2
    assert result["notes"][0]["fingering"] == {"string": 1, "fret": 0}
    assert all(n["fingering_confirmed"] is False for n in result["notes"])
    assert result["notes"][0]["source_id"] == "a"
    payload = render_gp(result)
    score = import_gp(base64.b64decode(payload["data"], validate=True))
    attacks = [n for n in score["events"] if not n["tie"]]
    assert [n["base_midi"] for n in attacks] == [64, 64, 67]
    assert [n["beat_position"]["num"] / n["beat_position"]["den"] for n in attacks] == [0.5, 3.75, 5]
    assert score["bar_count"] == 2
    assert not score["diagnostics"]
    assert any(n["tie"] for n in score["events"])


def test_collision_and_unplayable_block_export_without_discarding_evidence():
    items = candidates([
        observation("a", 64.0, 10000, 100000),
        observation("b", 67.0, 20000, 150000),
        observation("c", 35.0, 500000, 600000),
    ], TUNING, 24, 0)
    report = make_grid(items, TUNING, 24, 0, 120, 0)
    assert not report["exportable"]
    assert {r["source_id"] for r in report["issues"]} == {"a", "b", "c"}
    with pytest.raises(ValueError):
        render_gp(report)


def test_real_pcm_to_gp_without_imported_draft():
    rate = 44100
    samples = np.zeros(rate * 2, dtype=np.float32)
    for i, midi in enumerate([64, 67, 69]):
        t = np.arange(round(rate * 0.35)) / rate
        start = round(rate * (0.125 + 0.5 * i))
        samples[start:start + len(t)] = 0.5 * np.sin(2 * np.pi * 440 * 2 ** ((midi - 69) / 12) * t)
    features = extract_features(samples, AudioConfig(profile="mono-clean"), cancel=Event())
    items = candidates(features["observations"], TUNING, 24, 0)
    result = make_grid(items, TUNING, 24, 0, 120, 0)
    assert result["exportable"]
    score = import_gp(base64.b64decode(render_gp(result)["data"], validate=True))
    assert [n["base_midi"] for n in score["events"] if not n["tie"]] == [64, 67, 69]
