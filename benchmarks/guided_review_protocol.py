"""Local G2 counterbalanced study plan and integrity-bound G1 evaluation."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from random import Random

from benchmarks.guided_review_study import MAX_BYTES, SCHEMA, evaluate, exact_fields, unique_keys

PLAN_SCHEMA = "guided-review-plan.v1"


def _hex(value, length):
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{" + str(length) + "}", value) is None:
        raise ValueError("invalid lowercase hexadecimal identity")
    return value


def _digest(payload):
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(raw.encode("ascii")).hexdigest()


def create_plan(participants, seed, revision, rubric_sha256):
    """Allocate four equal cells; no participant information or results."""
    if type(participants) is not int or not 8 <= participants <= 200 or participants % 4:
        raise ValueError("participants must be a multiple of four between 8 and 200")
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("invalid allocation seed")
    _hex(revision, 40)
    _hex(rubric_sha256, 64)
    cells = [
        (mode, clip) for mode in ("standard", "guided") for clip in ("clip-a", "clip-b")
    ] * (participants // 4)
    Random(seed).shuffle(cells)
    roster = [
        {
            "participant": f"p{i:03d}",
            "order": [mode, "guided" if mode == "standard" else "standard"],
            "clips": [clip, "clip-b" if clip == "clip-a" else "clip-a"],
        }
        for i, (mode, clip) in enumerate(cells, 1)
    ]
    payload = {
        "schema": PLAN_SCHEMA, "application_revision": revision, "rubric_sha256": rubric_sha256,
        "seed": seed, "study": {"schema": SCHEMA, "plan": roster, "sessions": []},
    }
    return {**payload, "plan_sha256": _digest(payload)}


def evaluate_plan(plan, study, expected_sha256):
    """Verify the frozen plan, then delegate scoring to the unchanged G1 evaluator."""
    exact_fields(plan, ("schema", "application_revision", "rubric_sha256", "seed", "study", "plan_sha256"))
    exact_fields(plan["study"], ("schema", "plan", "sessions"))
    exact_fields(study, ("schema", "plan", "sessions"))
    if type(plan["study"]["plan"]) is not list:
        raise ValueError("invalid planned roster")
    expected = _hex(expected_sha256, 64)
    canonical = create_plan(
        len(plan["study"]["plan"]), plan["seed"], plan["application_revision"], plan["rubric_sha256"]
    )
    if plan != canonical or canonical["plan_sha256"] != expected:
        raise ValueError("plan differs from frozen assignment")
    if study["schema"] != SCHEMA or study["plan"] != canonical["study"]["plan"]:
        raise ValueError("study roster differs from frozen assignment")
    report = evaluate(study)
    return {
        **report, "plan_sha256": expected, "application_revision": canonical["application_revision"],
        "rubric_sha256": canonical["rubric_sha256"],
        "plan_integrity": "matches operator-supplied retained digest; not proof of study conduct",
    }


def _read(path):
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("study input exceeds 1 MiB")
    return json.loads(raw, object_pairs_hook=unique_keys)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--participants", type=int, required=True)
    plan.add_argument("--seed", type=int, required=True)
    plan.add_argument("--revision", required=True)
    plan.add_argument("--rubric-sha256", required=True)
    report = sub.add_parser("report")
    report.add_argument("--plan", type=Path, required=True)
    report.add_argument("--study", type=Path, required=True)
    report.add_argument("--expected-sha256", required=True)
    args = parser.parse_args()
    try:
        if args.action == "plan":
            result = create_plan(args.participants, args.seed, args.revision, args.rubric_sha256)
        else:
            result = evaluate_plan(_read(args.plan), _read(args.study), args.expected_sha256)
    except (ValueError, TypeError, OSError, RecursionError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
