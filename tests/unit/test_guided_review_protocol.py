"""G2: freeze the assignment before collecting measurements."""

from copy import deepcopy

import pytest

from benchmarks.guided_review_protocol import create_plan, evaluate_plan

REVISION = "a" * 40
RUBRIC = "b" * 64


def plan():
    return create_plan(8, 62001, REVISION, RUBRIC)


def test_four_cells_balanced_and_reproducible():
    p = plan()
    assert p == plan()
    assert len(p["plan_sha256"]) == 64
    cells = [(row["order"][0], row["clips"][0]) for row in p["study"]["plan"]]
    assert sorted(cells) == sorted([("standard", "clip-a"), ("standard", "clip-b"),
                                    ("guided", "clip-a"), ("guided", "clip-b")] * 2)
    assert p["study"]["sessions"] == []
    assert p["application_revision"] == REVISION


@pytest.mark.parametrize("n", [0, 7, 9, 201, True])
def test_invalid_roster(n):
    with pytest.raises(ValueError):
        create_plan(n, 1, REVISION, RUBRIC)


def test_blank_study_never_passes_and_immutable():
    p = plan()
    study = deepcopy(p["study"])
    before = deepcopy(p)
    report = evaluate_plan(p, study, p["plan_sha256"])
    assert report["gate"]["passed"] is False
    assert report["missing_sessions"] == 16
    assert report["application_revision"] == REVISION
    assert report["plan_sha256"] == p["plan_sha256"]
    assert p == before and study == p["study"]


def test_plan_tampering_and_wrong_external_digest_rejected():
    p = plan()
    study = deepcopy(p["study"])
    with pytest.raises(ValueError):
        evaluate_plan(p, study, "0" * 64)
    study["plan"].pop()
    with pytest.raises(ValueError):
        evaluate_plan(p, study, p["plan_sha256"])
    p["application_revision"] = "c" * 40
    with pytest.raises(ValueError):
        evaluate_plan(p, p["study"], p["plan_sha256"])


def test_no_private_fields_or_prefilled_sessions_in_plan():
    p = plan()
    p["study"]["sessions"].append({"participant": "p01"})
    with pytest.raises(ValueError):
        evaluate_plan(p, p["study"], p["plan_sha256"])
    p = plan()
    p["name"] = "private"
    with pytest.raises(ValueError):
        evaluate_plan(p, p["study"], p["plan_sha256"])
