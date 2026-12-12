# G1 — local paired usability acceptance

## Why
R10 reduced hypothetical remaining errors but failed the strong-false gate.
G1 changes the workflow, not the engine. An improved interface must make
people faster without worsening the actual score. No algorithm promotion.

## Protocol (freeze before recruiting)
At least eight consenting musicians. Assign pseudonymous participant IDs,
two distinct matched-difficulty excerpts, and balanced standard/guided
order before any session. Counterbalance excerpt-to-mode assignment within
each unordered excerpt pair (difference <=1), as well as first mode overall.
Same application commit, machine, analysis configuration, draft difficulty,
task instructions, and independent scoring rubric for both conditions.
Use independently annotated excerpts, not the training/reference signal as
an answer shown to participants. Preserve the preassigned roster. Aborted
or missing sessions cannot be silently dropped or replaced.
Stopwatch wall_ms includes compute waits; compute_wait_ms is measured
nonoverlapping time spent waiting for computation, not listening or thinking.
Active = wall - compute wait. Record errors on final pitch and string/fret
separately using the frozen rubric; unintended modifications count changes
outside the requested task. Record commands, accepted/rejected decisions.
Independent assessor should be blinded to mode where feasible.
Do not infer real time saving from CI or the number of controls.

## Input
Local JSON object with exactly schema, plan, sessions:
schema = guided-review-study.v1.
plan: list of {participant, order:[standard,guided] or reverse,
clips:[clip-a,clip-b] in corresponding session order}.
sessions: list of {participant, mode, clip, status:completed, wall_ms,
compute_wait_ms, pitch_errors, fingering_errors, unintended_edits,
commands, accepted, rejected}. For aborted sessions use only participant,
mode, clip, status:aborted. Missing session = absent record.
Only opaque IDs matching ASCII [A-Za-z0-9_-]{1,32}, no names, paths, media,
free-form text, timestamps, raw GP or fingerprints. Operator is responsible
for pseudonymization. Integers are nonnegative and at most 2^53-1; active time strictly positive.
Strict fields and identity matching; no duplicate participants or sessions.
Limit 200 planned participants, 400 sessions and 1 MiB input. No network,
automatic telemetry, project changes, persistent user tracking or uploads.

## Predeclared decision
Evaluate only complete pairs, but gate fails if any planned session is
missing/aborted, fewer than 8 complete pairs, or counterbalance fails.
Median paired reduction = median(1-guided_active/standard_active) >=0.30.
No increase in summed pitch or fingering errors; no participant may
have more unintended edits under guided mode. Report individual pairs,
wall time, counts, and descriptive paired participant bootstrap percentile
95% interval (10,000 draws, seed 61801). A small study is not proof of
population noninferiority; no statistical significance claim. No fabricated
observations or pass. A passing report is a product acceptance signal,
not an automatic release decision.

## Use
Run from repository root:
python -m benchmarks.guided_review_study path/to/local-study.json
The report prints to stdout; no output file, no dependency changes.
The local study JSON and output must stay outside the repository. Do not
commit participant-level records. Tests use synthetic fixture values only.
