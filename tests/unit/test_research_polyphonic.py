"""Conservative secondary-pitch hypotheses, never confirmed fingerings."""

import numpy as np
import pytest

from tab_refiner.research_polyphonic import secondary_pitch, secondary_notes

TUNING = [64, 59, 55, 50, 45, 40]


def frequency(midi):
    return 440 * 2 ** ((midi - 69) / 12)


def test_harmonics_of_one_string_are_not_new_notes():
    f = frequency(55)
    assert secondary_pitch([(f, 1.0), (2*f, .8), (3*f, .6)], 55, TUNING) is None


def test_distinct_fundamental_with_independent_harmonic():
    f, g = frequency(55), frequency(60)
    peaks = [(f, 1.0), (2*f, .8), (g, .6), (2*g, .3)]
    assert secondary_pitch(peaks, 55, TUNING) == 60


def test_single_unexplained_peak_is_not_sufficient():
    f, g = frequency(55), frequency(60)
    assert secondary_pitch([(f, 1.0), (2*f, .8), (g, .6)], 55, TUNING) is None


def test_octave_ambiguity_is_not_confirmed():
    f = frequency(55)
    assert secondary_pitch([(f, 1.0), (2*f, 1.0), (4*f, .8)], 55, TUNING) is None


def test_actual_pcm_two_notes_and_primary_not_modified():
    t = np.arange(44100) / 44100
    f, g = frequency(55), frequency(60)
    samples = (.25*np.sin(2*np.pi*f*t) + .15*np.sin(4*np.pi*f*t)
               + .2*np.sin(2*np.pi*g*t) + .1*np.sin(4*np.pi*g*t)).astype(np.float32)
    primary = [{"midi": 55, "onset_us": 0, "offset_us": 1000000}]
    before = [dict(primary[0])]
    notes = secondary_notes(samples, primary, TUNING)
    assert primary == before
    assert len(notes) == 1
    assert notes[0]["midi"] == 60
    assert notes[0]["offset_us"] - notes[0]["onset_us"] >= 500000
    assert notes[0]["selected_fingering"] is None


def test_silence_and_no_primary_abstain():
    samples = np.zeros(44100, dtype=np.float32)
    assert secondary_notes(samples, [], TUNING) == []
    assert secondary_notes(samples, [{"midi": 55, "onset_us": 0, "offset_us": 1000000}], TUNING) == []


def test_invalid_input_rejected():
    with pytest.raises(ValueError):
        secondary_notes(np.array([np.nan]), [], TUNING)
