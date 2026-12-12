# Performance Intelligence — R10: active musical inquiry

## Product direction

The user works on the music, not on analysis configuration. Keep the score
as the primary surface, and use evidence-linked questions only when they
can reduce effort. Three boundaries: observable evidence, explicit human
answers, and reviewed project commands. No cloud AI, no automatic edits,
no changes to production inference or GP schema.

First capability: ask for the timing of the most ambiguous draft note
rather than request uniformly spaced manual anchors. This is a research
spike, not a new production control. Future workflow redesign depends on
measured value, not more controls.

## Locked development protocol

Use the existing R9 GuitarSet roster and oracle isolated excerpts, the
existing R4 synthetic corruption rates (0/25/50%) and seeds. This is a reused
development dataset, not fresh independent validation. Use paired long
and short observations from R4 and unchanged compare_draft; final scoring
uses the baseline audio only.

All modes receive the same two endpoint anchors, then two more:
- endpoints: two anchors, descriptive lower-cost control.
- uniform: two additional anchors at rounded one-third and two-thirds.
- active: recompute long/short alignments after each accepted anchor.
  Select an unqueried interior event by the following frozen order:
  one view missing match first; then greatest absolute onset discrepancy
  (cap at 1 second); then greatest index distance from existing anchors;
  then earliest index. Both views missing carry no discrepancy evidence.
  Missing/shared/duplicate match evidence is treated as unavailable.
  No annotations, true onset, reference pitch, answer, or label may enter
  the selector. Only the selected event's simulated answer is revealed.

Each queried event receives its annotated onset relative to the crop
with a fixed event-specific ±40ms uniform noise draw (seed 61701+clip
ordinal). This simulates correct event identity and imperfect clicking;
it does NOT establish actual human effort or correct identity. Identical
event indices receive identical noise across modes/rates. If an answer
violates monotonicity, do not substitute another event: retain the prior
valid anchors and report the rejected answer. Count attempts separately
from accepted anchors. Maximum four requests, including endpoints.

Primary comparison: active vs uniform at equal four-request budget.
Require >=100 unique notes and >=4 players, zero rejected answers and
dropped groups in active, strictly fewer remaining errors across 25/50%,
no additional harm to clean notes or strong false proposals at any rate,
repair recall loss <=2 percentage points per corrupted rate. Report
per-player, per-rate, accepted/attempt counts and selected indices; no
promotion regardless of development result. No tuning after results.
Use hypothetical accept-all residual error metric for comparability only,
never actually apply proposals. Failure is a useful outcome.

## Future acceptance

On a separately held-out roster and real user drafts, compare against
ordinary manual review, with actual correct-note repairs, active time,
queries answered, errors remaining, and ability to skip an ambiguous
question. Target >=30% less active time with noninferior final error and
no extra unintended changes; target is proposed, not achieved.
Before UI integration, design a score-centered question card with
explicit confirm/skip, evidence provenance, stale/revision guards,
local-only data and undo. Do not infer calibrated confidence from
disagreement. Do not remove existing manual tools.

## Execution log
Initial test-only CI 48963060587 and implementation CI 48963136569 stopped
at Ruff (import spacing and closure binding), before executing R10 assertions.
Corrected without changing the locked policy or gate. Corrected test-only
revision: 0e67ccba6df20d4a84606ebb1ad609691f05c92e. RED/GREEN not yet observed for this selector.
