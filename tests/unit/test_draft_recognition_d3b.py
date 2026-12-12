"""D3b roster must not overlap the D3a development tracks."""

import pytest

from benchmarks.draft_recognition_d3b import holdout_tracks
from benchmarks.phrase_dataset_r11 import PLAYERS, choose_tracks


def names():
    return [f"{p}_{i:02d}_solo" for p in PLAYERS for i in range(8)]


def test_disjoint_filename_only_roster():
    ids = names()
    heldout = holdout_tracks(list(reversed(ids)))
    assert heldout == [f"{p}_{i:02d}_solo" for p in PLAYERS for i in (4, 5)]
    assert not set(heldout) & set(choose_tracks(ids) + choose_tracks(ids, offset=2))


def test_missing_track_fails_without_replacement():
    ids = [n for n in names() if not n.startswith("05_") or n < "05_05_solo"]
    with pytest.raises(ValueError):
        holdout_tracks(ids)


def test_duplicate_identity_rejected():
    ids = names()
    with pytest.raises(ValueError):
        holdout_tracks([*ids, ids[0]])
