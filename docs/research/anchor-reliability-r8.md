# R8 — wrong-note anchor diagnostic

R7 passed on reused real clips but showed modest effects and synthetic harms.
Test wrong note identity, not just timing jitter, before designing UI.

## Frozen protocol
- Same R4/R7 crops, drafts, seeds and corruption levels; original audio.
  Four exact anchors, four with independent +/-40ms timing noise (R7),
  and four exact with second anchor shifted to previous or next true note
  onset (keep declared beat unchanged). Endpoint identity unchanged.
  Reject invalid monotonic sets; count separately; do not silently repair.
- Actual production compare_draft for all scenarios. Diagnostic only:
  for each anchor rerun comparison without that anchor, keeping other three.
  If the same event has exactly one unique observation and onset differs
  >100ms from supplied anchor, label conflict; within threshold supported;
  missing, shared or merged observation unknown. No reference labels used
  in diagnostic. Support is not proof of correct identity.
- Report correction/harm metrics, per-anchor status, wrong anchor detection,
  correct anchor false alarms and unknowns. Count every injected wrong
  anchor in denominator, including invalid sets (reported separately).
- Primary diagnostic gate on real clips: conflict recall >=0.60 across both
  adjacent-note directions combined; false alarms <=0.10 on clean exact
  and noisy anchors combined; >=40 notes across >=2 tracks. Report each
  scenario and corruption rate separately. Unknowns do not count as detection.
- This is a warning only: no deleting anchors, auto-correction, or changes
  to proposal actionability. Same data and performer, simulated human errors,
  not independent real-world validation. No production changes.
