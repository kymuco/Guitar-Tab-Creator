from copy import deepcopy
from threading import Event

import pytest

from tab_refiner.audio import AudioConfig
from tab_refiner.media import Cancelled
from tab_refiner.research_alignment import align_full_phrase


def group(midi, i):
    return {"base_midi": midi, "beat_position": {"num": i, "den": 1},
            "onset_us": i * 500000, "offset_us": (i + 1) * 500000, "locked_fields": []}


def obs(midi, i):
    return {"midi": midi, "onset_us": i * 200000, "offset_us": i * 200000 + 150000,
            "periodicity": 0.99}


@pytest.mark.parametrize("weight", [0.0, 0.45])
def test_complete_monotonic_path_with_insertions(weight):
    groups = [group(60, 0), group(64, 1), group(67, 2)]
    observations = [obs(60, 0), obs(90, 1), obs(64, 2), obs(67, 3)]
    before = deepcopy((groups, observations))
    path, cost = align_full_phrase(groups, observations, {"anchors": []}, AudioConfig(), Event(),
                                   rank_weight=weight)
    assert path == [(0, [0]), (None, [1]), (1, [2]), (2, [3])]
    assert cost >= 0
    assert (groups, observations) == before


def test_all_input_events_accounted_for():
    groups = [group(60, 0), group(64, 1)]
    observations = [obs(60, 0)]
    path, _ = align_full_phrase(groups, observations, {"anchors": []}, AudioConfig(), Event())
    assert [i for i, _ in path if i is not None] == [0, 1]
    assert [j for _, js in path for j in js] == [0]
    assert (1, []) in path


def test_empty_inputs_and_cancel():
    config, state = AudioConfig(), {"anchors": []}
    assert align_full_phrase([], [], state, config, Event()) == ([], 0.0)
    cancel = Event()
    cancel.set()
    with pytest.raises(Cancelled):
        align_full_phrase([group(60, 0)], [obs(60, 0)], state, config, cancel)


def test_anchored_or_non_order_inputs_rejected():
    with pytest.raises(ValueError):
        align_full_phrase([], [], {"anchors": [{"beat": {"num": 0, "den": 1}, "time_us": 0}]},
                          AudioConfig(), Event())
    with pytest.raises(ValueError):
        align_full_phrase([], [], {"anchors": []}, AudioConfig(alignment="rhythm"), Event())


def test_rank_regularization_prefers_corresponding_order():
    # Unregularized global cost is tied: a single 60 can match either written 60.
    groups = [group(60, 0), group(62, 1), group(60, 2)]
    observations = [obs(60, 0), obs(62, 1), obs(60, 2)]
    path, _ = align_full_phrase(groups, observations, {"anchors": []}, AudioConfig(), Event(),
                               rank_weight=0.45)
    assert path == [(0, [0]), (1, [1]), (2, [2])]
