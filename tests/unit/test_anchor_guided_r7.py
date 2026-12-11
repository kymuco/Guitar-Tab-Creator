from copy import deepcopy

import pytest

from benchmarks.anchor_guided_r7 import make_anchors


def notes():
    return [{"onset_us": 1000000 + i * 100000} for i in range(10)]


def test_endpoints_and_even_spacing():
    truth = notes()
    before = deepcopy(truth)
    anchors = make_anchors(truth, 1000000, 4)
    assert [a["beat"]["num"] for a in anchors] == [0, 3, 6, 9]
    assert [a["time_us"] for a in anchors] == [0, 300000, 600000, 900000]
    assert truth == before
    assert make_anchors(truth, 1000000, 0) == []


def test_noise_is_bounded_deterministic_and_clipped():
    truth = notes()
    exact = make_anchors(truth, 1000000, 2)
    noisy = make_anchors(truth, 1000000, 2, noise_us=40000, seed=61601)
    assert noisy == make_anchors(truth, 1000000, 2, noise_us=40000, seed=61601)
    assert [a["beat"] for a in noisy] == [a["beat"] for a in exact]
    assert all(a["time_us"] >= 0 and abs(a["time_us"] - b["time_us"]) <= 40000
               for a, b in zip(noisy, exact))


def test_invalid_anchor_inputs():
    with pytest.raises(ValueError):
        make_anchors(notes(), 1000000, 11)
    with pytest.raises(ValueError):
        make_anchors(notes(), 1000000, 2, noise_us=-1)
    with pytest.raises(ValueError):
        make_anchors([{"onset_us": 20}, {"onset_us": 10}], 0, 2)
