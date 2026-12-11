from benchmarks.heldout_r3 import match_indices, overlap_flags, score


def note(pitch, onset, end):
    return {"midi": pitch, "onset_us": onset, "offset_us": end}


def test_one_to_one_and_offset():
    truth = [note(60, 100000, 300000), note(60, 120000, 400000)]
    predicted = [note(60, 110000, 300000)]
    assert len(match_indices(predicted, truth)) == 1
    assert match_indices(predicted, truth, offset=True) == {0}


def test_cardinality_over_nearest():
    truth = [note(60, 0, 100000), note(60, 50000, 150000)]
    predicted = [note(60, 40000, 140000), note(60, 90000, 190000)]
    assert match_indices(predicted, truth) == {0, 1}


def test_overlap_is_strictly_more_than_10ms():
    truth = [note(60, 0, 100000), note(64, 90000, 200000), note(67, 180000, 300000)]
    assert overlap_flags(truth) == [False, True, True]


def test_empty_predictions_count_misses():
    result = score([], [note(60, 0, 100000)])
    assert result["pitch_onset"]["f1"] == 0
    assert result["pitch_onset"]["precision"] is None
    assert result["strata"]["isolated"] == {"reference": 1, "tp": 0}
