# R4 — paired draft-correction evaluation

R3 short-window R1 passed track-holdout candidate gate; R2 preference failed.
R4 compares only original audio vs R1, with unchanged compare_draft and
production confidence gates. No application integration or parameter tuning.

## Frozen development protocol
- Nine R3 EGSet12 tracks, select up to two longest contiguous nonoverlapping
  runs per track (minimum 8 notes, maximum 32; ties earliest). Only pitches
  representable on standard six-string guitar, MIDI 40..88, rounded within
  0.5 semitone. Strict nonoverlap, no polyphony intentionally in the excerpts.
  Crop from first onset minus up to 150 ms to final offset plus up to 150 ms,
  constrained by adjacent reference events. This is oracle excerpt selection,
  not a claim of automatic detection. Dataset used previously: development.
- R1 rapid synthetic fixtures are a separate control, exclude pitches outside
  standard guitar. Each identical clip gets drafts with 0%, 25%, 50% corrupt
  pitches (floor counts), deterministic seed 61521 + clip ordinal; choose
  feasible offsets from -2,-1,1,2,12,-12. Draft order only, no true timestamps,
  no anchors, no locked fields, no rhythm or technique claim.
- R1 features use short YIN frames and short observations; copy time and
  long-window harmonic_midi from original analysis to preserve the existing
  harmonic agreement gate as a shared, correlated witness. Do not pretend
  that this is a separate independent estimator or change gate thresholds.
- Compare actual pitch proposals: correct actionable repairs, wrong actionable
  edits to clean notes and still-wrong notes, strong subset, repair recall,
  proposal precision, hypothetical errors if all actionable proposals accepted.
  No actual edits performed; acceptance remains manual in product.
- Development gate on real excerpts: R1 repair recall >= baseline and
  precision >= baseline minus 0.02; net remaining pitch errors strictly
  fewer, harm to clean notes no greater, strong false proposals no greater,
  and no increase in harm on the clean control. Report all corruption levels
  independently, no cherry-picking. Require >=40 real notes across >=2 tracks
  before scoring the gate. Passing is not production acceptance.
- Same audio and draft for both engines, no label access in inference.
  Tests check scoring and corruption; CI stores full per-case counts and
  provenance. No new dependencies or production modifications.
