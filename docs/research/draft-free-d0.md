# D0 — draft-free note candidates (research only)

The original product needs GP. D0 tests the prerequisite for a new workflow:
audio -> time-stamped measured note candidates -> human clarification ->
eventual editable draft. No GP output, tempo quantization, polyphonic
transcription, automatic fingering choice or product API. Do not confuse
an observation with a written note. Preserve even weak/unplayable events.
No neural networks or new dependencies.

Use existing stage 6.10 mono-clean extract_features without expected_midis.
For each observation round primary MIDI, enumerate all physically possible
string/fret pairs given explicitly supplied tuning/capo/fret count; never
replace an unplayable primary with a different pitch. Preserve measured
alternatives as pitches, no implied confirmation. Use existing strong
acoustic thresholds (periodicity >=.97, spread <18 cents, frames >=12)
only to categorize review priority; not confidence/probability. No chosen
fingering even when only one possible. Overlap and repeated notes remain
separate observations. Actual rhythm, silence, technique and string
identity are unresolved. Pure bounded input validation, no file I/O.

## Frozen D0 benchmark
Use all 24 solo tracks already selected in R11/R12 (first four per player),
verified same archives. Full PCM, no oracle crops or reference note counts
passed to extraction. Same data reused for development, not new holdout.
Evaluate all annotations, including polyphony and out-of-range notes.
Match rounded MIDI and onset within 50ms one-to-one (per pitch,
chronological greedy earliest compatible match; maximum cardinality
for ordered fixed-tolerance intervals). Report precision, recall, F1,
isolated/overlapping reference recall, and counts by track/player.
Compare all playable candidates vs strong-only selection (diagnostic,
not a production deletion policy); also report unplayable observations.
Primary feasibility gate on all playable candidates: >=100 reference notes,
>=4 players, precision >=.80, isolated recall >=.70. Gate is an engineering
target, not evidence of human usefulness. Full polyphonic recall must be
reported, never claim chord recovery. No tuning after this run; do not
promote based on development data. Real note identity and fingering need
independent annotated verification before creating GP. UI would expose
uncertain notes and allow explicit correction, not silently guess.
Existing R11/R12 not modified. Hosted CI only.

Implementation candidate: pure projection and full-track benchmark. Test-only baseline 2ad31a2b3a0961ce6f4e2148c90d16255510051b. Bounds: 4–6 strings, 1–36 physical frets, capo within fret count, <=2400 observations. If an observation violates the contract, evaluation stops rather than silently excluding it. The comparison is not an improvement in DSP; strong-only is a selection diagnostic. No test results assumed until CI completes.
