# Research R2 — adaptive multi-resolution (fixed development protocol)

R1 demonstrated short-window gains for synthetic rapid notes, mixed external
results and unsafe visual discounting on confident octave errors. R2 isolates
audio window selection; visual discounting is not promoted.

## Predeclared policies
Use independently decoded 4096 and 2048 sample YIN paths on identical
44.1 kHz PCM and original hop/flux. No annotations or draft at inference.
Use short near flux peaks (threshold 0.6, radius 4 frames); otherwise prefer
long only for agreeing low pitch (<= MIDI 55, difference <= 0.5 semitone);
prefer short on remaining voiced frames, fall back to a single voiced path.
Conservative variant additionally abstains on simultaneous voiced estimates
differing by >= 1 semitone, including near transients. These are heuristics,
not calibrated confidence. Segment all variants with existing segmenter.

## Evaluation
- Same fixed R1 rapid clips and EGSet12 01/06/12 (development, not held-out).
- New mixed-duration guitar/bass synthetic sequences, seeds 61401–61403,
  clean and weak fundamental, with alternating 60/90/150/350 ms durations;
  pitches include low bass. Use fmin=25 for *all* compared variants on mixed
  clips only. Existing rapid/external use unchanged default configuration.
- Compare baseline, short, adaptive and conservative on identical samples.
  Report micro pitch+onset F1, offset F1, precision/recall, per-case results,
  selector decision counts and coverage. Report low-pitch and fast subsets
  using one-to-one matched events; no truth at inference.
- Development success target: adaptive micro F1 exceeds both fixed windows
  on new mixed clips without >0.02 absolute loss vs short on R1 rapid or
  external aggregate. Conservative variant must be evaluated separately;
  abstention can lower recall and is not automatic evidence of safety.
- No promotion regardless of results until independent held-out and
  real audio+video evaluation. No production changes, no new dependency.
- CI only; all results must be observed, not inferred from passing tests.
