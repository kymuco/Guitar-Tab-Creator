"""Joint pitch hypotheses: independent harmonics and simultaneous string capacity."""

import pytest

from tab_refiner.research_joint_pitches import joint_hypotheses

TUNING = [64, 59, 55, 50, 45, 40]


def hz(midi):
    return 440 * 2 ** ((midi - 69) / 12)


def peaks(pitches):
    return [(hz(p) * h, a) for p in pitches for h, a in ((1, 1.0), (2, 0.6), (3, 0.3))]


def test_joint_chord_without_primary_seed():
    report = joint_hypotheses(peaks([55, 60, 64]), TUNING, 24, 0)
    assert report["hypotheses"][0]["pitches"] == [55, 60, 64]
    assert report["selected_pitches"] is None


def test_single_harmonic_series_does_not_reward_extra_octave():
    report = joint_hypotheses(peaks([55]), TUNING, 24, 0)
    assert report["hypotheses"][0]["pitches"] == [55]


def test_impossible_assignment_excluded():
    report = joint_hypotheses(peaks([64, 65]), [64, 59, 55, 50], 1, 0)
    assert all(h["pitches"] != [64, 65] for h in report["hypotheses"])


def test_empty_and_weak_evidence():
    assert joint_hypotheses([], TUNING, 24, 0)["hypotheses"] == []
    assert joint_hypotheses([(hz(55), 1.0)], TUNING, 24, 0)["hypotheses"] == []


def test_order_invariance():
    data = peaks([55, 60])
    assert joint_hypotheses(data, TUNING, 24, 0) == joint_hypotheses(data[::-1], TUNING, 24, 0)


@pytest.mark.parametrize("data", [[(0, 1)], [(100, float("nan"))], [(100, -1)], [(100, 1)] * 65])
def test_invalid_peaks(data):
    with pytest.raises(ValueError):
        joint_hypotheses(data, TUNING, 24, 0)
