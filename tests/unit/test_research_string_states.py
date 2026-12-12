"""Exact fixed-string support across overlapping note intervals."""

from copy import deepcopy
from itertools import product
from random import Random

import pytest

from tab_refiner.research_string_states import solve_string_states

TUNING = [64, 59, 55, 50]


def note(identity, midi, start, end):
    return {"source_id": identity, "midi": midi, "onset_us": start, "offset_us": end}


def pairs(report, identity):
    row = next(n for n in report["notes"] if n["source_id"] == identity)
    return [(f["string"], f["fret"]) for f in row["supported_options"]]


def test_future_note_constrains_sustained_note():
    notes = [note("a", 64, 0, 30), note("b", 65, 10, 20)]
    before = deepcopy(notes)
    result = solve_string_states(notes, TUNING, 5, 0)
    assert result["status"] == "feasible"
    assert pairs(result, "a") == [(2, 5)]
    assert pairs(result, "b") == [(1, 1)]
    assert all(n["selected_fingering"] is None for n in result["notes"])
    assert notes == before


def test_locally_feasible_slices_can_be_globally_impossible():
    notes = [note("a", 64, 0, 30), note("b", 65, 0, 10), note("c", 60, 20, 30)]
    result = solve_string_states(notes, TUNING, 5, 0)
    assert result["status"] == "infeasible"
    assert result["reason"] == "continuity"
    assert result["failure_time_us"] == 20
    assert pairs(result, "a") == []


def test_unison_keeps_both_assignments_and_released_strings_reusable():
    notes = [note("a", 64, 0, 10), note("b", 64, 0, 10), note("c", 65, 10, 20)]
    result = solve_string_states(notes, TUNING, 5, 0)
    assert result["status"] == "feasible"
    assert pairs(result, "a") == pairs(result, "b") == [(1, 0), (2, 5)]
    assert pairs(result, "c") == [(1, 1)]


def test_capability_and_capo():
    result = solve_string_states([note("a", 64, 0, 1)], TUNING, 5, 2)
    assert pairs(result, "a") == [(2, 3)]
    assert solve_string_states([note("a", 20, 0, 1)], TUNING, 5, 0)["reason"] == "unplayable"
    notes = [note(str(i), 64, 0, 10) for i in range(5)]
    assert solve_string_states(notes, TUNING, 5, 0)["reason"] == "capacity"
    notes = [note("a", 65, 0, 10), note("b", 65, 0, 10)]
    assert solve_string_states(notes, TUNING, 5, 0)["reason"] == "string_conflict"
    assert solve_string_states([], TUNING, 5, 0)["status"] == "empty"


def test_matches_exhaustive_global_assignments_on_seeded_cases():
    rng = Random(60121)
    for _ in range(80):
        notes = []
        for i in range(rng.randint(1, 5)):
            start = rng.randrange(4)
            notes.append(note(str(i), rng.randint(55, 66), start, start + rng.randint(1, 3)))
        options = [
            [(s, n["midi"] - p) for s, p in enumerate(TUNING, 1) if 0 <= n["midi"] - p <= 5]
            for n in notes
        ]
        feasible = []
        for assignment in product(*options):
            if all(
                assignment[i][0] != assignment[j][0]
                or min(a["offset_us"], b["offset_us"]) <= max(a["onset_us"], b["onset_us"])
                for i, a in enumerate(notes) for j, b in enumerate(notes) if i < j
            ):
                feasible.append(assignment)
        result = solve_string_states(notes, TUNING, 5, 0)
        assert (result["status"] == "feasible") == bool(feasible)
        for i, n in enumerate(notes):
            assert pairs(result, n["source_id"]) == sorted({a[i] for a in feasible})


@pytest.mark.parametrize("notes", [
    [note("a", True, 0, 1)],
    [note("a", 64, 2, 1)],
    [note("a", 64, -1, 1)],
    [note("a", 64, 0, 1), note("a", 65, 1, 2)],
    [note(str(i), 64, i, i+1) for i in range(257)],
])
def test_reject_invalid_or_unbounded_inputs(notes):
    with pytest.raises(ValueError):
        solve_string_states(notes, TUNING, 5, 0)
