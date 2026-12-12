"""Draft-free candidates preserve measured evidence and explicit unknowns."""

from copy import deepcopy

import pytest

from tab_refiner.research_draft_free import candidates

TUNING = [64, 59, 55, 50, 45, 40]


def obs(midi=64.1, **changes):
    return {
        "id": "o1", "midi": midi, "onset_us": 100000, "offset_us": 500000,
        "periodicity": 0.99, "spread_cents": 10.0, "frames": 15,
        "alternatives": [64, 76], **changes,
    }


def test_measured_pitch_and_all_fingerings_without_committing_one():
    source = [obs()]
    original = deepcopy(source)
    result = candidates(source, TUNING, 24, 0)
    note = result[0]
    assert note["source_id"] == "o1"
    assert note["midi"] == 64
    assert note["onset_us"] == 100000
    assert note["fingerings"] == [
        {"string": 1, "fret": 0}, {"string": 2, "fret": 5},
        {"string": 3, "fret": 9}, {"string": 4, "fret": 14},
        {"string": 5, "fret": 19}, {"string": 6, "fret": 24},
    ]
    assert note["selected_fingering"] is None
    assert note["review_priority"] == "ordinary"
    assert note["measured_alternatives"] == [76]
    assert source == original


def test_low_pitch_and_weak_observation_do_not_invent_notes():
    low = candidates([obs(35)], TUNING, 24, 0)[0]
    assert low["midi"] is None
    assert low["fingerings"] == []
    assert low["review_priority"] == "unplayable"
    weak = candidates([obs(periodicity=0.9)], TUNING, 24, 0)[0]
    assert weak["midi"] == 64
    assert weak["review_priority"] == "uncertain"
    assert weak["selected_fingering"] is None


def test_capo_relative_frets_and_bass():
    note = candidates([obs(43, alternatives=[])], [43, 38, 33, 28], 24, 2)[0]
    assert note["fingerings"] == [
        {"string": 2, "fret": 3}, {"string": 3, "fret": 8}, {"string": 4, "fret": 13},
    ]


@pytest.mark.parametrize("changes", [
    {"midi": float("nan")}, {"periodicity": 1.1}, {"frames": True},
    {"offset_us": 100000}, {"onset_us": -1}, {"alternatives": [True]},
])
def test_invalid_observation_rejected(changes):
    with pytest.raises(ValueError):
        candidates([obs(**changes)], TUNING, 24, 0)


def test_duplicate_identity_and_invalid_tuning():
    with pytest.raises(ValueError):
        candidates([obs(), obs()], TUNING, 24, 0)
    with pytest.raises(ValueError):
        candidates([obs()], [64, 59, 55], 24, 0)


def test_empty_is_empty():
    assert candidates([], TUNING, 24, 0) == []
