"""Exact fixed-pitch string feasibility; does not identify the played fingering."""

from .research_draft_free import candidates


def _assignments(active, options):
    """All injective assignments, in active note order (at most 6! states)."""
    def visit(prefix, used):
        if len(prefix) == len(active):
            yield prefix
            return
        for string in options[active[len(prefix)]]:
            if string not in used:
                yield from visit((*prefix, string), used | {string})
    return list(visit((), set()))


def _join(left_ids, left_states, right_ids, right_states):
    """Filter right states by equality of strings for every continuing note."""
    shared = sorted(set(left_ids) & set(right_ids))
    left_indices = [left_ids.index(i) for i in shared]
    right_indices = [right_ids.index(i) for i in shared]
    signatures = {tuple(state[j] for j in left_indices) for state in left_states}
    return [state for state in right_states if tuple(state[j] for j in right_indices) in signatures]


def solve_string_states(notes, tuning, fret_count, capo):
    """Return all string/fret options supported by at least one complete path."""
    candidates([], tuning, fret_count, capo)
    if not isinstance(notes, list) or len(notes) > 256:
        raise ValueError("require at most 256 fixed-pitch events")
    seen = set()
    rows, options = [], []
    for note in notes:
        if not isinstance(note, dict) or not {"source_id", "midi", "onset_us", "offset_us"} <= note.keys():
            raise ValueError("invalid event fields")
        identity, midi, start, end = (note[k] for k in ("source_id", "midi", "onset_us", "offset_us"))
        if (
            not isinstance(identity, str) or not 1 <= len(identity) <= 128 or identity in seen
            or type(midi) is not int or not 0 <= midi <= 127
            or type(start) is not int or type(end) is not int or not 0 <= start < end <= 120_000_000
        ):
            raise ValueError("invalid or repeated fixed-pitch event")
        seen.add(identity)
        strings = [s for s, pitch in enumerate(tuning, 1) if capo <= midi - pitch <= fret_count]
        options.append(strings)
        rows.append({
            "source_id": identity, "midi": midi, "onset_us": start, "offset_us": end,
            "individual_options": [{"string": s, "fret": midi - tuning[s-1] - capo} for s in strings],
            "supported_options": [], "selected_fingering": None,
        })

    report = {
        "schema": "string-states-s1.v1", "status": "empty", "reason": None,
        "failure_time_us": None, "notes": rows, "write_authority": False,
    }

    def fail(reason, time):
        return {**report, "status": "infeasible", "reason": reason, "failure_time_us": time}

    if not rows:
        return report
    unplayable = [row["onset_us"] for row, strings in zip(rows, options, strict=True) if not strings]
    if unplayable:
        return fail("unplayable", min(unplayable))
    boundaries = sorted({t for row in rows for t in (row["onset_us"], row["offset_us"])})
    layers = []
    previous_ids, previous_states = [], [()]
    for time in boundaries[:-1]:
        active = [i for i, row in enumerate(rows) if row["onset_us"] <= time < row["offset_us"]]
        if len(active) > len(tuning):
            return fail("capacity", time)
        states = _assignments(active, options)
        if not states:
            return fail("string_conflict", time)
        reachable = _join(previous_ids, previous_states, active, states)
        if not reachable:
            return fail("continuity", time)
        layers.append((active, reachable))
        previous_ids, previous_states = active, reachable

    supports = [set() for _ in rows]
    next_ids, next_states = [], [()]
    for active, reachable in reversed(layers):
        viable = _join(next_ids, next_states, active, reachable)
        for state in viable:
            for i, string in zip(active, state, strict=True):
                supports[i].add(string)
        next_ids, next_states = active, viable
    for row, strings in zip(rows, supports, strict=True):
        row["supported_options"] = [f for f in row["individual_options"] if f["string"] in strings]
    return {**report, "status": "feasible"}
