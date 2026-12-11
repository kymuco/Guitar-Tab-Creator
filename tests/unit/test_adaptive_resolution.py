from copy import deepcopy

import pytest

from tab_refiner.adaptive_resolution import select_frames


def frame(midi, periodicity=0.95):
    return {
        "midi": midi,
        "periodicity": periodicity if midi is not None else 0.0,
        "rms": 0.2,
        "candidates": [{"midi": midi, "score": periodicity, "periodicity": periodicity}],
    }


def test_transient_prefers_short_and_preserves_inputs():
    long = [frame(60) for _ in range(25)]
    short = [frame(60) for _ in range(25)]
    short[12] = frame(64)
    flux = [0.0] * 25
    flux[12] = 1.0
    before = deepcopy((long, short, flux))
    selected, decisions = select_frames(long, short, flux)
    assert selected[12]["midi"] == 64
    assert decisions[12] == "short_transient"
    assert (long, short, flux) == before


def test_stable_low_note_prefers_long():
    long = [frame(40) for _ in range(25)]
    short = [frame(40.2) for _ in range(25)]
    selected, decisions = select_frames(long, short, [0.0] * 25)
    assert selected[12]["midi"] == 40
    assert decisions[12] == "long_low_agreement"


def test_octave_conflict_abstains_in_conservative_mode():
    long = [frame(52) for _ in range(25)]
    short = [frame(64) for _ in range(25)]
    selected, decisions = select_frames(long, short, [0.0] * 25, conservative=True)
    assert selected[12]["midi"] is None
    assert selected[12]["periodicity"] == 0
    assert decisions[12] == "abstain_conflict"


def test_silence_and_lengths():
    selected, decisions = select_frames([frame(None)], [frame(None)], [0.0])
    assert selected[0]["midi"] is None
    assert decisions == ["unvoiced"]
    assert select_frames([], [], []) == ([], [])
    with pytest.raises(ValueError):
        select_frames([frame(60)], [], [0.0])


def test_no_stable_conflict_is_hidden():
    long = [frame(52) for _ in range(25)]
    short = [frame(64) for _ in range(25)]
    selected, decisions = select_frames(long, short, [0.0] * 25)
    assert selected[12]["midi"] in (52, 64)
    assert decisions[12] == "short_conflict"
