from copy import deepcopy
from itertools import product
from random import Random
from threading import Event

import pytest

from tab_refiner.fusion import search_paths, transition
from tab_refiner.joint_inference import exact_paths
from tab_refiner.media import Cancelled


def note(fret, cost=0.0, string=1):
    return {"kind": "note", "string": string, "fret": fret, "cost": cost}


def path_indices(path):
    return tuple(step["candidate_index"] for step in path["steps"])


def oracle(segments):
    costs = []
    for indices in product(*(range(len(s["candidates"])) for s in segments)):
        total = 0.0
        previous = None
        for i, (s, ci) in enumerate(zip(segments, indices)):
            current = s["candidates"][ci]
            elapsed = s["onset_us"] - segments[i - 1]["onset_us"] if i else 1
            total += current["cost"] + transition(previous, current, elapsed)
            previous = current
        costs.append(total)
    return sorted(costs)


@pytest.mark.parametrize("seed", range(12))
def test_exact_matches_exhaustive_oracle(seed):
    rng = Random(seed)
    segments = [
        {
            "onset_us": i * 100000,
            "candidates": [
                note(rng.randrange(25), rng.randrange(10) / 10, rng.randrange(1, 7)),
                note(rng.randrange(25), rng.randrange(10) / 10),
                {"kind": "unknown", "cost": 0.8},
            ],
        }
        for i in range(4)
    ]
    before = deepcopy(segments)
    paths = exact_paths(segments, Event(), keep=5)
    assert [p["cost"] for p in paths] == pytest.approx(oracle(segments)[:5])
    assert len({path_indices(p) for p in paths}) == 5
    assert exact_paths(segments, Event(), keep=5) == paths
    assert segments == before
    assert paths[0]["cost"] <= search_paths(segments, Event())[0]["cost"] + 1e-12


def test_global_beam_can_drop_optimal_prefix():
    segments = [
        {"onset_us": 0, "candidates": [note(0) for _ in range(24)]},
        {"onset_us": 1000000, "candidates": [note(0), note(24)]},
        {"onset_us": 1000001, "candidates": [note(24)]},
    ]
    assert exact_paths(segments, Event())[0]["cost"] == pytest.approx(0.06)
    assert search_paths(segments, Event())[0]["cost"] == pytest.approx(0.12)


def test_empty_single_state_and_cancel():
    assert exact_paths([], Event()) == [{"cost": 0.0, "steps": []}]
    assert len(exact_paths([{"onset_us": 0, "candidates": [note(0)]}], Event())) == 1
    cancel = Event()
    cancel.set()
    with pytest.raises(Cancelled):
        exact_paths([], cancel)


@pytest.mark.parametrize("cost", [float("nan"), float("inf"), -float("inf")])
def test_invalid_cost(cost):
    with pytest.raises(ValueError, match="nonfinite"):
        exact_paths([{"onset_us": 0, "candidates": [note(0, cost)]}], Event())


def test_bad_chain():
    with pytest.raises(ValueError):
        exact_paths([{"onset_us": 0, "candidates": []}], Event())
    with pytest.raises(ValueError):
        exact_paths([{"onset_us": 2, "candidates": [note(0)]},
                     {"onset_us": 1, "candidates": [note(0)]}], Event())
    with pytest.raises(ValueError):
        exact_paths([], Event(), keep=True)
