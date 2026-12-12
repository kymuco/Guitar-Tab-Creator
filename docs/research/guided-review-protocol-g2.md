# G2 — run a real musician study, not another UI feature

Use the exact I1 candidate f58233b94fbc3f8dca6bb412e19f0f278d4e5765
(PR #2), or explicitly freeze a later reviewed revision before recruiting.
Both conditions use the SAME build and engine; only entry into standard
or guided review differs. G1 evaluator remains unchanged. No user data in CI.

## Operator sequence
1. Select two distinct, comparable monophonic excerpts A/B with existing
   GP drafts and consented or licensed audio. Freeze the starting drafts,
   reference pitch and fingering annotation, task instructions and scoring
   rubric locally. Match difficulty, length, initial errors and ambiguity;
   keep reference answers hidden. Train on a separate practice excerpt.
2. Create a plan for 8, 12, 16 ... 200 participants, using four balanced
   cells (standard first/clip A, standard first/clip B, guided first/clip A,
   guided first/clip B). Each participant sees both modes and both clips,
   but never the same clip twice. Seeded randomized order assigns slots,
   not recruited identities. Assign slots in enrollment order, without
   choosing based on skill or result. Keep a separate consent list locally.
3. Save the plan JSON and SHA-256 locally before first session. Record
   actual build revision, frozen rubric SHA-256 and planned roster. A hash
   detects changes relative to an independently retained value; does not
   prove timing, consent, or honesty of the study.
4. Standard mode: open Audio Review tab. Guided: click Check Performance
   on score. Same initial settings, playback equipment and time limit.
   Start at task reveal with media and draft ready; stop at participant
   declaring the reviewed result finished or the fixed limit. Record all
   nonoverlapping compute-wait intervals, including import only if it
   falls within measured task; do not subtract listening/thinking time.
   Reset to untouched draft for each session. No coaching except identical
   written instructions. Record aborted sessions rather than replacing them.
5. Score both exported results against the frozen rubric, blinded to mode
   where feasible. Count wrong pitch and string/fret independently; do not
   penalize a predeclared equivalent fingering, or silently treat unknown
   string as known. For each task choose a reference with verifiable
   fingering and define missing/extra notes and ties before study.
   Count unintended edits outside requested task. Record commands and
   accepted/rejected decisions using local history or observer notes.
6. Fill sessions in a separate local copy of the generated study JSON.
   Missing means absent; aborted contains only participant/mode/clip/status.
   Do not use zeros for unmeasured metrics. Run the protocol evaluator
   with the previously retained plan hash. Retain all outcomes. G1's
   30% median active-time target and nonincrease gates remain unchanged.

## Commands
From repository root (study tooling branch, not the application):
python -m benchmarks.guided_review_protocol plan --participants 8 --seed 62001 --revision f58233b94fbc3f8dca6bb412e19f0f278d4e5765 --rubric-sha256 YOUR_64_LOWERCASE_HEX_DIGEST
Save stdout locally outside the repository. It contains a plan and
plan_sha256; retain that hash separately before measurements. Copy the
nested study object to a new local JSON file, fill sessions, and run:
python -m benchmarks.guided_review_protocol report --plan PATH_TO_PLAN --study PATH_TO_STUDY --expected-sha256 RETAINED_PLAN_HASH
No files written by the tool, no network, no telemetry. CLI rejects
unknown/duplicate fields, plan mismatch, malformed hashes and invalid
sessions via the existing evaluator. Hash binds plan + revision + rubric,
not the actual executable or accuracy of observations. Report remains
descriptive and never authorizes release.

## Research disposition
R11 and R12 passed their frozen development/track-transfer gates:
43 vs 42 and 63 vs 62 wrong proposals found compared with periodicity.
R12 bootstrap delta vs periodicity [-8, 12]. No promotion; the complex
policy does not yet justify added runtime/interaction. Focus on I1
usability. Actual study has not been performed; no synthetic result
may be presented as user acceptance. Manual methodology review only,
not independent ARA seal or security audit.

## Verification scope
Test-only baseline 530bbb44b993cead2bcb48ff4abe87c7592fd4f1 (CI 48974148196). Existing G1 evaluator and all application code unchanged. The wrapper recreates the seeded four-cell allocation, checks the separately retained plan digest and exact roster, then calls G1. This is local planning tooling, not instrumentation or a release gate override. CI outcomes must be verified on exact implementation revision.
