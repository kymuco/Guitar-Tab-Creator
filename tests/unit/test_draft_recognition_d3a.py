"""Short-window draft-free evaluation and strict one-to-one matching."""

from copy import deepcopy

import numpy as np

from benchmarks.draft_free_d0 import match
from tab_refiner.audio import AudioConfig, extract_features
from tab_refiner.research_audio import short_window_observations


def test_short_window_preserves_baseline_and_recovers_tone():
    t = np.arange(22050) / 44100
    samples = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    config = AudioConfig()
    baseline = extract_features(samples, config)
    before = deepcopy(baseline)
    notes = short_window_observations(samples, config, baseline)
    assert notes and any(abs(n["midi"] - 69) < 0.5 for n in notes)
    assert all(n["offset_us"] > n["onset_us"] >= 0 for n in notes)
    assert baseline == before


def test_short_window_silence():
    samples = np.zeros(11025, dtype=np.float32)
    config = AudioConfig()
    assert short_window_observations(samples, config, extract_features(samples, config)) == []


def test_matching_diagnostics_do_not_count_reference_twice():
    truth = [{"midi": 64, "onset_us": 100000}, {"midi": 67, "onset_us": 400000}]
    predictions = [{"midi": 64, "onset_us": 180000}, {"midi": 64, "onset_us": 190000},
                   {"midi": 69, "onset_us": 410000}]
    assert match(predictions, truth) == set()
    assert match(predictions, truth, tolerance_us=100000) == {0}
    assert match(predictions, truth, pitch_sensitive=False) == {1}
