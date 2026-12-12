# D2 — fixed-grid rhythm hypotheses, no invented tempo

D1 exact implementation 9277d10c27503d24caeb1c1e734fb07a0c76be80,
CI 48981526485: 170 Python each OS, 11 browser tests, GP round-trip including
synthetic PCM with no input score. D0 rerun 48981297131 at e9d5784: 24 full
GuitarSet tracks, 1615 reference notes, 1746 playable predictions, 860 matches,
precision .492554, recall .532508, F1 .511752, isolated recall .561261,
overlapping recall .469307. Strong only precision .704918, recall .213003.
Gate false. No automatic-quality claim. Recording is the primary input;
GP editor remains the correction surface.

D2 scope: generate alternative constant-tempo 4/4 sixteenth-grid hypotheses
from ordered observed attacks. First observed attack is a grid reference,
not an inferred downbeat or start of bar. Require >=6 distinct attacks and
>=1.5s span, at most 2400 observations, <=120s. Search all integer BPM 40..240,
round to nearest sixteenth using integer rational arithmetic (ties-to-even).
Reject any grid with two attacks mapping to one tick. Compute median absolute
error and 90th percentile nearest-rank absolute error; admit candidates
median <=25ms, p90 <=50ms, median within 10ms of best eligible median.
Return every admitted candidate, deterministic rank by median, p90, BPM.
If no candidate: no_fit; if one: candidate; otherwise ambiguous. Never
select a BPM automatically; one candidate is not proof of tempo. No beat
accent, syncopation, triplets, variable tempo or meter detection. CLI
suggestion mode outputs JSON only and never writes a GP; explicit --bpm
still required for export. The same D1 audio pipeline feeds suggestions.
Do not confuse acceptable quantization with correct musical rhythm.

D0 diagnosis: report relaxed 100ms same-pitch onset matching, and onset-only
50ms matching with pitch ignored; also original 50ms metric for direct
comparison. Counts not additive: relaxed vs original can expose timing
sensitivity, onset-only indicates event detection ceiling at that tolerance,
not proof of pitch causality. No reference data enters inference. Reuse
full 24 tracks and pinned archives, no change to D0 gate or DSP. Research
only; no main or PR changes from this branch. Real BPM truth not measured;
synthetic tests are contract evidence, not musical performance evidence.
UI plan: offer a compact tempo choice with audition; don't hide ambiguity
under a confidence percentage. Show origin and residuals in details.

Manual security review: pure bounded arithmetic, no new external I/O or
dependencies; existing CLI exclusive output publication retained. No
independent audit or interactive visual testing.

CLI: `uv run python -m tab_refiner.research_draft_export recording.wav --suggest-grid`.
Use the proposed BPM and origin explicitly with the D1 export command.
Candidates beyond the D1 tick bound are also excluded. Test-only baseline dde6ddaca23f60ba1d950a2dc71721b7acaf1745.
No changes to D1 score exporter or production review APIs. New diagnostics
are descriptive and keep the original matcher defaults. Full CI pending.
