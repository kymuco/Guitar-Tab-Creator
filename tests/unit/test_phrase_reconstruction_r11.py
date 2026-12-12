import itertools
from threading import Event

import pytest

from tab_refiner.alignment import align_sequence
from tab_refiner.audio import AudioConfig
from tab_refiner.research_phrase import mapping_costs


CONFIG = AudioConfig(alignment="order")
STATE = {"anchors": [], "timing": {}}


def group(midi, i):
    return {"base_midi": midi, "beat_position": {"num": i, "den": 1}, "locked_fields": []}


def obs(midi, i):
    return {"midi": midi, "periodicity": 1.0, "onset_us": i * 100000, "offset_us": (i + 1) * 100000}


def oracle(groups, observations):
    n, m = len(groups), len(observations)
    scores = [dict() for _ in groups]

    def visit(i, j, cost, mappings):
        if i == n:
            for k, mapping in enumerate(mappings):
                scores[k][mapping] = min(scores[k].get(mapping, float("inf")), cost)
            return
        visit(i + 1, j, cost + 2.2, [*mappings, ()])
        if j == m:
            return
        visit(i, j + 1, cost + (0.35 if i == 0 else 1.7), mappings)
        pitch_cost = min(2.0, abs(groups[i]["base_midi"] - observations[j]["midi"]) / 3)
        visit(i + 1, j + 1, cost + pitch_cost, [*mappings, (j,)])
        if j + 1 < m and observations[j]["midi"] == observations[j + 1]["midi"]:
            visit(i + 1, j + 2, cost + pitch_cost + 0.4, [*mappings, (j, j + 1)])
    visit(0, 0, 0, [])
    return scores


@pytest.mark.parametrize("pitches", list(itertools.product((60, 64), repeat=3)))
def test_exact_mapping_costs_against_exhaustive_paths(pitches):
    groups = [group(p, i) for i, p in enumerate(pitches[:2])]
    observations = [obs(p, i) for i, p in enumerate(pitches)]
    result = mapping_costs(groups, observations, STATE, CONFIG, Event())
    expected = oracle(groups, observations)
    assert len(result) == len(expected)
    for actual, truth in zip(result, expected):
        assert actual == pytest.approx(truth)
    path, cost = align_sequence(groups, observations, STATE, CONFIG, Event())
    for index, mapped in path:
        if index is not None:
            assert result[index][tuple(mapped)] == pytest.approx(cost)


def test_empty_observations_and_bounds():
    assert mapping_costs([group(60, 0)], [], STATE, CONFIG, Event()) == [{(): 2.2}]
    with pytest.raises(ValueError):
        mapping_costs([group(60, i) for i in range(129)], [], STATE, CONFIG, Event())
    with pytest.raises(ValueError):
        mapping_costs([group(60, 0)], [], {"anchors": [{"beat": {"num": 0, "den": 1}, "time_us": 0}]}, CONFIG, Event())


def test_empty_groups():
    assert mapping_costs([], [obs(60, 0)], STATE, CONFIG, Event()) == []
