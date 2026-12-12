"""Temporal joint-pitch hypotheses and real PCM, research only."""

from itertools import product

import numpy as np
import pytest

from tab_refiner.research_joint_timeline import decode_frames, joint_notes

TUNING = [64, 59, 55, 50, 45, 40]


def h(pitches, score):
    return {"pitches": pitches, "score": score}


def test_temporal_context_beats_single_frame_winner():
    frames = [[h([55], .8)], [h([60], .81), h([55], .75)], [h([55], .8)]]
    assert decode_frames(frames) == [(55,), (55,), (55,)]


def test_empty_evidence_forces_silence():
    assert decode_frames([[h([55], .8)], [], [h([55], .8)]]) == [(55,), (), (55,)]


def test_decoder_matches_exhaustive_objective():
    frames = [[h([55], .6), h([55, 60], .8)], [h([60], .7), h([55, 60], .65)],
              [h([55], .5), h([60], .4)]]
    options = [[((), 0.0)] + [(tuple(row["pitches"]), row["score"]) for row in f] for f in frames]

    def objective(path):
        states = [()] + [state for state, _ in path] + [()]
        return sum(score for _, score in path) - .2 * sum(
            len(set(a) ^ set(b)) for a, b in zip(states[:-1], states[1:], strict=True)
        )

    selected = decode_frames(frames)
    path = [next(row for row in opts if row[0] == s) for opts, s in zip(options, selected, strict=True)]
    assert objective(path) == pytest.approx(max(objective(p) for p in product(*options)))


def test_actual_pcm_chord_and_silence():
    samples = np.zeros(44100, dtype=np.float32)
    t = np.arange(22050) / 44100
    for pitch in (55, 60):
        f = 440 * 2 ** ((pitch - 69) / 12)
        samples[11025:33075] += (.15*np.sin(2*np.pi*f*t) + .09*np.sin(4*np.pi*f*t)
                                 + .045*np.sin(6*np.pi*f*t)).astype(np.float32)
    before = samples.copy()
    notes = joint_notes(samples, TUNING, 24, 0)
    assert {n["midi"] for n in notes} == {55, 60}
    assert all(n["offset_us"] - n["onset_us"] >= 300000 for n in notes)
    assert all(n["selected_fingering"] is None for n in notes)
    assert np.array_equal(samples, before)
    assert joint_notes(np.zeros(44100), TUNING, 24, 0) == []


@pytest.mark.parametrize("frames", [[[h([55, 55], .4)]], [[h([55], float("nan"))]],
                                      [[h([True], .4)]], [[h([55], .4), h([55], .5)]]])
def test_invalid_hypothesis(frames):
    with pytest.raises(ValueError):
        decode_frames(frames)
