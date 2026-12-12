"""R10 question selection: only draft identities and observable match evidence."""

import pytest

from tab_refiner.research_inquiry import choose_question


IDS = tuple(f"event-{i}" for i in range(8))


def match(i, t, observation=None):
    return {"event_id": IDS[i], "onset_us": t,
            "observation_ids": [observation or f"obs-{i}"]}


def test_prefers_disagreement_over_uniform_spacing():
    a = [match(i, i * 100000) for i in range(8)]
    b = [match(i, i * 100000 + (210000 if i == 1 else 0)) for i in range(8)]
    assert choose_question(IDS, {0, 7}, a, b) == 1
    assert choose_question(IDS, {0, 1, 7}, a, b) == 4


def test_one_missing_view_has_priority():
    a = [match(i, i * 100000) for i in range(8)]
    b = [match(i, i * 100000 + (900000 if i == 3 else 0)) for i in range(8) if i != 5]
    assert choose_question(IDS, {0, 7}, a, b) == 5


def test_no_evidence_uses_spacing_and_exhaustion():
    assert choose_question(IDS, {0, 7}, [], []) == 3
    assert choose_question(IDS, {0, 3, 7}, [], []) == 5
    assert choose_question(IDS, set(range(8)), [], []) is None


def test_shared_or_duplicate_match_is_not_unique_evidence():
    a = [match(1, 100000, "shared"), match(2, 200000, "shared"), match(3, 300000)]
    b = [match(1, 999999), match(2, 999999), match(3, 300000)]
    # Missing reliable evidence in one view for both 1 and 2: prefer spacing.
    assert choose_question(IDS, {0, 7}, a, b) == 2
    assert choose_question(IDS, {0, 7}, [match(1, 10), match(1, 20)], [],) == 3


@pytest.mark.parametrize("anchors", [{-1, 7}, {0, 8}, {True, 7}, {0}])
def test_invalid_anchor_identity(anchors):
    with pytest.raises(ValueError):
        choose_question(IDS, anchors, [], [])


def test_invalid_observation_and_identity():
    with pytest.raises(ValueError):
        choose_question(IDS, {0, 7}, [{"event_id": "foreign", "onset_us": 0, "observation_ids": ["x"]}], [])
    with pytest.raises(ValueError):
        choose_question(IDS, {0, 7}, [match(1, float("nan"))], [])
    with pytest.raises(ValueError):
        choose_question(("x", "x"), {0, 1}, [], [])
