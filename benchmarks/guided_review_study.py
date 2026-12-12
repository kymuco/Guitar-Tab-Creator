"""Local, aggregate-only paired product acceptance evaluator."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from statistics import median

SCHEMA = "guided-review-study.v1"
MODES = ("standard", "guided")
ID = re.compile(r"[A-Za-z0-9_-]{1,32}", re.ASCII)
METRICS = (
    "wall_ms", "compute_wait_ms", "pitch_errors", "fingering_errors",
    "unintended_edits", "commands", "accepted", "rejected",
)
MAX_INTEGER = 2**53 - 1
MAX_BYTES = 1024 * 1024


def exact_fields(row, fields):
    if type(row) is not dict or set(row) != set(fields):
        raise ValueError("unexpected or missing fields")


def identifier(value):
    if type(value) is not str or ID.fullmatch(value) is None:
        raise ValueError("expected opaque identifier")
    return value


def validate(data):
    exact_fields(data, ("schema", "plan", "sessions"))
    if data["schema"] != SCHEMA:
        raise ValueError("unsupported study schema")
    plan, sessions = data["plan"], data["sessions"]
    if type(plan) is not list or not 1 <= len(plan) <= 200:
        raise ValueError("invalid plan size")
    if type(sessions) is not list or len(sessions) > 400:
        raise ValueError("invalid session count")
    assignments = {}
    first_modes = Counter()
    excerpt_modes = defaultdict(Counter)
    for row in plan:
        exact_fields(row, ("participant", "order", "clips"))
        participant = identifier(row["participant"])
        order, clips = row["order"], row["clips"]
        if order not in (list(MODES), list(reversed(MODES))):
            raise ValueError("invalid condition order")
        if type(clips) is not list or len(clips) != 2:
            raise ValueError("expected two excerpts")
        a, b = map(identifier, clips)
        if a == b or participant in assignments:
            raise ValueError("duplicate participant or excerpt")
        assignments[participant] = dict(zip(order, (a, b)))
        first_modes[order[0]] += 1
        excerpt_pair = tuple(sorted((a, b)))
        excerpt_modes[excerpt_pair][assignments[participant]["standard"]] += 1
    observed = {}
    for row in sessions:
        if type(row) is not dict or row.get("status") not in ("completed", "aborted"):
            raise ValueError("invalid session status")
        fields = ("participant", "mode", "clip", "status")
        exact_fields(row, (*fields, *METRICS) if row["status"] == "completed" else fields)
        participant = identifier(row["participant"])
        mode, clip = row["mode"], identifier(row["clip"])
        if mode not in MODES or assignments.get(participant, {}).get(mode) != clip:
            raise ValueError("session does not match plan")
        key = participant, mode
        if key in observed:
            raise ValueError("duplicate session")
        if row["status"] == "completed":
            for metric in METRICS:
                value = row[metric]
                if type(value) is not int or not 0 <= value <= MAX_INTEGER:
                    raise ValueError("metrics must be bounded nonnegative integers")
            if row["compute_wait_ms"] >= row["wall_ms"]:
                raise ValueError("active time must be positive")
        observed[key] = row
    balanced_order = abs(first_modes["standard"] - first_modes["guided"]) <= 1
    balanced_excerpts = all(
        abs(counts[pair[0]] - counts[pair[1]]) <= 1 for pair, counts in excerpt_modes.items()
    )
    return assignments, observed, balanced_order, balanced_excerpts


def bootstrap_interval(values):
    if not values:
        return None
    rng = Random(61801)
    n = len(values)
    draws = sorted(median(rng.choices(values, k=n)) for _ in range(10000))
    return [draws[249], draws[9749]]


def evaluate(data):
    """Report paired observations without silently excluding incomplete participants."""
    assignments, observed, balanced_order, balanced_excerpts = validate(data)
    pairs = []
    incomplete = []
    missing = aborted = 0
    for participant, assignment in sorted(assignments.items()):
        states = {}
        for mode in MODES:
            row = observed.get((participant, mode))
            states[mode] = row["status"] if row else "missing"
            missing += int(states[mode] == "missing")
            aborted += int(states[mode] == "aborted")
        if any(states[mode] != "completed" for mode in MODES):
            incomplete.append({"participant": participant, "sessions": states})
            continue
        pair = {"participant": participant, "clips": dict(assignment)}
        for mode in MODES:
            row = observed[participant, mode]
            pair.update({f"{mode}_{metric}": row[metric] for metric in METRICS})
            pair[f"{mode}_active_ms"] = row["wall_ms"] - row["compute_wait_ms"]
        pair["active_reduction"] = 1 - pair["guided_active_ms"] / pair["standard_active_ms"]
        pairs.append(pair)
    reductions = [pair["active_reduction"] for pair in pairs]
    reduction = median(reductions) if reductions else None
    totals = {
        mode: {
            metric: sum(pair[f"{mode}_{metric}"] for pair in pairs)
            for metric in (*METRICS, "active_ms")
        }
        for mode in MODES
    }
    checks = {
        "sample_size": len(pairs) >= 8,
        "complete_roster": missing == aborted == 0,
        "counterbalanced": balanced_order and balanced_excerpts,
        "active_time_target": reduction is not None and reduction >= 0.30,
        "pitch_nonincrease": bool(pairs) and totals["guided"]["pitch_errors"] <= totals["standard"]["pitch_errors"],
        "fingering_nonincrease": bool(pairs)
        and totals["guided"]["fingering_errors"] <= totals["standard"]["fingering_errors"],
        "no_extra_unintended_edits": bool(pairs)
        and all(p["guided_unintended_edits"] <= p["standard_unintended_edits"] for p in pairs),
    }
    return {
        "schema": "guided-review-study-report.v1",
        "planned_participants": len(assignments), "complete_pairs": len(pairs),
        "missing_sessions": missing, "aborted_sessions": aborted,
        "balanced_order": balanced_order, "balanced_excerpts": balanced_excerpts,
        "median_active_reduction": reduction, "bootstrap_95": bootstrap_interval(reductions),
        "totals_complete_pairs": totals, "pairs": pairs, "incomplete": incomplete,
        "gate": {"checks": checks, "passed": all(checks.values())},
        "scope": "operator-supplied measurements; descriptive product gate, not statistical noninferiority",
        "release_authorized": False,
    }


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    with args.input.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        parser.error("study input exceeds 1 MiB")
    try:
        data = json.loads(raw, object_pairs_hook=unique_keys)
        report = evaluate(data)
    except (ValueError, UnicodeError, RecursionError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
