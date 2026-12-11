from copy import deepcopy

import numpy as np
import pytest

from tab_refiner.audio import AudioConfig, extract_features
from tab_refiner.research_audio import short_window_observations


@pytest.mark.parametrize("harmonic", [False, True])
def test_short_window_tracks_sustained_tone(harmonic):
    t = np.arange(22050) / 44100
    samples = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    config = AudioConfig()
    baseline = extract_features(samples, config)
    before = deepcopy(baseline)
    result = short_window_observations(samples, config, baseline, harmonic=harmonic)
    assert result
    assert any(abs(note["midi"] - 69) < 0.5 for note in result)
    assert all(note["offset_us"] > note["onset_us"] >= 0 for note in result)
    assert baseline == before


def test_silence_remains_unanswered():
    samples = np.zeros(11025, dtype=np.float32)
    config = AudioConfig()
    baseline = extract_features(samples, config)
    assert short_window_observations(samples, config, baseline) == []
