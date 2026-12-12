"""Freeze disjoint filename-only R12 roster; never replace missing tracks."""

import pytest

from benchmarks.phrase_dataset_r11 import PLAYERS, choose_tracks


def ids():
    return [f"{p}_{n}_solo" for p in PLAYERS for n in range(6)]


def test_rosters_are_disjoint_and_order_independent():
    names = ids()
    development = choose_tracks(names)
    heldout = choose_tracks(list(reversed(names)), offset=2)
    assert development == [f"{p}_{n}_solo" for p in PLAYERS for n in (0, 1)]
    assert heldout == [f"{p}_{n}_solo" for p in PLAYERS for n in (2, 3)]
    assert not set(development) & set(heldout)


def test_missing_holdout_roster_never_falls_back():
    names = [n for n in ids() if not n.startswith("05_") or n in ("05_0_solo", "05_1_solo", "05_2_solo")]
    with pytest.raises(ValueError):
        choose_tracks(names, offset=2)


@pytest.mark.parametrize("offset", [-1, 1, 3, True, 2.0])
def test_unsupported_offsets_rejected(offset):
    with pytest.raises(ValueError):
        choose_tracks(ids(), offset=offset)
