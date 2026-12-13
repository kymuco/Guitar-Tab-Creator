# G1 — Musician pilot: usable tablature, not a feature count

Status: proposed protocol, no participants recruited or results measured.
Prepared against A7.2 GREEN (2cff7625e5f120a460cce41772c228413a7094b8,
Workstation 49090677647); A7.3 decisions and UI require full GREEN
before the tested candidate is frozen. This document is not release
approval or an independent audit.

## Decision

Does the local audio-to-tab workflow reduce the time a guitarist
needs to obtain a usable, editable Guitar Pro transcription of an
unfamiliar recording? Does the historical observation queue add
useful value beyond the same provisional draft?

Primary hypothesis: at least 30% median paired active-time reduction
relative to manual transcription, without trading away completion
or musical quality. Secondary, exploratory hypothesis: the queue
reduces active search/correction time relative to the same draft
without queue guidance. Attention marks are not correct-note labels.

## Scope and admission

- At least eight consenting guitarists as a feasibility pilot, not a
  powered confirmatory trial. Recruit beyond the developers; record
  coarse playing/transcription experience, not names in study data.
- Freeze exact candidate commit, installer/build hash, OS, baseline
  editor/version, hardware class, corpus manifest, task assignments,
  time cap and assessor rubric before observing participant outcomes.
- Require full candidate CI, actual local smoke on a clean Windows
  machine (create/reopen/seek/mark/undo/export/restore), successful
  reimport in the designated GP editor, and explicit known-limitations
  acknowledgement. CI packaging is not installation evidence.
- Use consented or original performances with permission for this
  study. No commercial recording redistribution, cloud upload,
  telemetry or automatic training. Keep WAV, GP and private notes local.
- Supported input only: mono PCM16 44.1 kHz WAV, standard tuning,
  known integer BPM, 4/4, single melodic line, 10–25 seconds.
  No chord/polyphonic, bend/glissando-heavy, rubato, or ensemble claims.
  Include a range of phrase density and attack variation, not only
  clean sinusoidal fixtures or previously tuned GuitarSet clips.
- Before recruitment, independently check that every task can be
  completed manually, that the candidate permits all necessary
  corrections within the chosen workflow, and that equivalent
  playable fingerings can be accepted. Inability to complete a
  task because editing is unsupported is a product limitation:
  record the screening failure, do not silently remove difficult
  tasks after data collection. Do not claim general transcription.

## Experimental conditions

A: participant's chosen familiar manual GP-compatible editor,
audio playback with speed/loop allowed, no automatic transcription.
B: candidate with audio-generated provisional tab, ordinary editing
and audio playback; observation panel kept closed (participant
instruction, no production feature flag).
C: same candidate and settings as B, observation queue and historical
review marks available. No automatic corrections added for the test.

Use three different matched phrases per participant, avoiding
memorization of the same melody. Each phrase has an independent
reference onset/pitch/rhythm transcription and playable fingering
options, prepared before the study. Give known tempo/tuning equally.
Counterbalance six A/B/C orders (ABC, ACB, BAC, BCA, CAB, CBA);
rotate phrase-condition assignment separately using a frozen schedule.
With eight people balance is approximate; publish actual assignment
and do not claim perfect orthogonality. Randomize within experience
blocks if practical, with recorded seed. One unscored practice phrase
per workflow, equivalent instruction time, no researcher coaching
during timed tasks. Capture unsolicited help requests and deviations.
Do not attribute A–C effects uniquely to the queue because the editor
and initial draft differ; B–C is the narrower comparison.

## Session and outcomes

Cap each timed task at 20 minutes elapsed. Start at opening the
provided recording, stop at first exported GP declared usable by
participant or at cap/abandonment. Use wall clock plus observer
stopwatch for active human effort, separately classify machine-only
waiting and voluntary breaks. Searching/listening/editing/export
are active work; parallel human activity during processing is active.
Do not subtract usability friction, mistakes or recovery. Setup and
training occur before timing and are reported separately.
Record elapsed, active, wait, completion status, reason for failure,
requests for help, corrective edit count if observable, export
success and participant-rated usability (1–5 with anchored meanings).
Never log a fabricated zero for missing measurements.

Two independent assessors, blinded to condition where possible,
evaluate anonymized exported GP against the reference before revealing
assignment. Assess pitch/onset matching with fixed one-to-one 50 ms
tolerance against known tempo and origin, duration error, note
omissions/insertions, playable fingering and severe musical errors.
Record assessor disagreement; reconcile with a documented third
decision or retain uncertainty. Accept equivalent playable fingering,
not exact string/fret identity. Proposed usable gate: successful
reimport, onset/pitch F1 >= 0.95, no impossible fingering or severe
rhythmic error, and participant can play the intended phrase from
the tab. Fix rubric and assessor examples before the trial; no
post-hoc tolerance or task changes. The tool does not claim to infer
techniques or polyphonic notes in this pilot.

## Analysis and stop rules

Primary descriptive estimate among paired tasks passing usability:
median of participant-level 1 - active_C/active_A (positive is saving).
Also show every paired value and elapsed-time counterpart.
Report completion and quality for ALL assigned tasks, by condition.
For conservative feasibility sensitivity, replace unsuccessful
tasks by 20 min in a separate capped-effort analysis (not actual
active time); show failures and missingness explicitly. A successful
manual task with failed candidate cannot be counted as a saving.
Never present only successful exports. If A fails, that pair cannot
yield a meaningful usable-time ratio; report the count and reasons.
B–C comparison is exploratory and uses the same rules.
Report median, range, paired differences and raw anonymized rows;
small-n uncertainty and phrase/experience/order confounds remain.
No population-level significance or generalization claim.

Proceed to a larger study only if >=8 participants finish the
protocol, C usable completion count >= A and >=7/8 (for larger n
>=87.5%), median paired active reduction >=30%, no serious data loss
or silent unintended score edit, and no degradation in severe error
count. Require at least seven usable paired A/C tasks for the
time estimate. If B–C does not improve effort or perceived usefulness,
simplify/remove the review UX before adding more reasoning. If
criteria fail, investigate root causes and freeze a new protocol
before any repeat. A7.3 marks alone do not establish learning.
Do not change the threshold after seeing data.

## Privacy and evidence

Use participant codes P01 etc., task codes and anonymous condition
assignment. Keep consent and contact details separate. Participant
may stop/withdraw before aggregate anonymization. No names, raw
audio, score content, absolute paths, account details or identifiers
in shared results. Share only approved aggregate/anonymous rows
with missing values explicit. Preserve original recordings and
candidate version locally; no automatic repository upload.

## Manual acceptance checklist

- Create from recording, see provisional warning, open exactly one
  project, original playback ready, export GP and reimport.
- Show one historical observation, seek correct original position
  under shifted/scaled alignment, reject unavailable/other source.
- Save explicit reviewed/deferred mark, reload, undo/redo, backup
  and restore; score unchanged by mark.
- Test stale revision and interrupted/lost response; no optimistic
  confirmation, hidden duplicate action or silent data loss.
- Keyboard-only workflow, visible focus, zoom/text scaling, labels,
  readable contrast, touch targets; record actual device and failures.
- Validate that unrecognized notes and unsupported corrections
  are visible limitations rather than hidden success.

No user study, measurements, release or recruitment performed by
this commit. Real usability, audio/GP correctness, installability,
privacy review and license clearance remain open.
