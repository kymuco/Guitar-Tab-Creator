from io import BytesIO
from zipfile import ZipFile

import pytest

from benchmarks.independent_transfer_r9 import choose_tracks, members


def roster():
    return [f"{player:02d}_{label}_{style}" for player in range(6)
            for label in ("C", "A", "B") for style in ("solo", "comp")]


def test_fixed_roster_independent_of_input_order():
    expected = [f"{player:02d}_{label}_solo" for player in range(6) for label in ("A", "B")]
    assert choose_tracks(roster()) == expected
    assert choose_tracks(list(reversed(roster()))) == expected


def test_duplicate_or_missing_roster_rejected():
    with pytest.raises(ValueError):
        choose_tracks(roster() + [roster()[0]])
    with pytest.raises(ValueError):
        choose_tracks([i for i in roster() if not i.startswith("05_")])


def test_member_selection_does_not_extract_paths():
    with ZipFile(BytesIO(), "w") as archive:
        archive.writestr("folder/00_A_solo_mic.wav", b"test")
        archive.writestr("unrelated.txt", b"ignored")
        assert list(members(archive, "_mic.wav")) == ["00_A_solo"]
        archive.writestr("other/00_A_solo_mic.wav", b"duplicate")
        with pytest.raises(ValueError):
            members(archive, "_mic.wav")
