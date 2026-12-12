"""Test the local-only paired product acceptance evaluator."""

from copy import deepcopy

import pytest

from benchmarks.guided_review_study import evaluate


def fixture():
    plan, sessions = [], []
    for i in range(8):
        participant = f"p{i+1:02d}"
        order = ["standard", "guided"] if i % 2 == 0 else ["guided", "standard"]
        clips = ["clip-a", "clip-b"]
        plan.append({"participant": participant, "order": order, "clips": clips})
        for mode, clip in zip(order, clips):
            sessions.append({
                "participant": participant, "mode": mode, "clip": clip,
                "status": "completed", "wall_ms": 120000 if mode == "standard" else 85000,
                "compute_wait_ms": 20000, "pitch_errors": 1, "fingering_errors": 1,
                "unintended_edits": 0, "commands": 5, "accepted": 2, "rejected": 1,
            })
    return {"schema": "guided-review-study.v1", "plan": plan, "sessions": sessions}


def test_paired_active_time_not_wall_time_and_deterministic():
    data = fixture()
    before = deepcopy(data)
    result = evaluate(data)
    assert result["gate"]["passed"] is True
    assert result["complete_pairs"] == 8
    assert result["median_active_reduction"] == pytest.approx(0.35)
    assert result["bootstrap_95"] == pytest.approx([0.35, 0.35])
    assert result["pairs"][0]["standard_active_ms"] == 100000
    assert result["pairs"][0]["guided_active_ms"] == 65000
    assert data == before
    assert evaluate(data) == result


def test_missing_and_aborted_sessions_cannot_pass():
    data = fixture()
    data["sessions"].pop()
    data["sessions"][0] = {
        k: v for k, v in data["sessions"][0].items() if k in ("participant", "mode", "clip")
    }
    data["sessions"][0]["status"] = "aborted"
    result = evaluate(data)
    assert result["gate"]["passed"] is False
    assert result["complete_pairs"] == 6
    assert result["missing_sessions"] == 1
    assert result["aborted_sessions"] == 1


def test_error_increase_and_unbalanced_order_block_acceptance():
    data = fixture()
    next(s for s in data["sessions"] if s["mode"] == "guided")["pitch_errors"] = 2
    assert evaluate(data)["gate"]["checks"]["pitch_nonincrease"] is False
    data = fixture()
    next(s for s in data["sessions"] if s["mode"] == "guided")["unintended_edits"] = 1
    assert evaluate(data)["gate"]["checks"]["no_extra_unintended_edits"] is False
    data = fixture()
    row = data["plan"][1]
    row["order"].reverse()
    row["clips"].reverse()
    assert evaluate(data)["gate"]["checks"]["counterbalanced"] is False


@pytest.mark.parametrize("field,value", [
    ("wall_ms", True), ("compute_wait_ms", 120001), ("pitch_errors", -1),
    ("fingering_errors", 1.5), ("clip", "unplanned"), ("participant", "foreign"),
    ("status", "unknown"), ("commands", float("nan")),
])
def test_bad_inputs_fail_closed(field, value):
    data = fixture()
    data["sessions"][0][field] = value
    with pytest.raises(ValueError):
        evaluate(data)


def test_duplicate_unexpected_and_private_fields_rejected():
    data = fixture()
    data["sessions"].append(deepcopy(data["sessions"][0]))
    with pytest.raises(ValueError):
        evaluate(data)
    data = fixture()
    data["sessions"][0]["local_path"] = "private.wav"
    with pytest.raises(ValueError):
        evaluate(data)
    data = fixture()
    data["plan"][0]["clips"] = ["clip-a", "clip-a"]
    with pytest.raises(ValueError):
        evaluate(data)


def test_insufficient_roster_and_time_improvement():
    data = fixture()
    data["plan"] = data["plan"][:4]
    data["sessions"] = data["sessions"][:8]
    assert evaluate(data)["gate"]["checks"]["sample_size"] is False
    data = fixture()
    for row in data["sessions"]:
        if row["mode"] == "guided":
            row["wall_ms"] = 100000
    assert evaluate(data)["gate"]["checks"]["active_time_target"] is False
