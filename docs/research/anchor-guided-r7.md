# R7 — value of sparse manual anchors

R6 primary rank prior failed; global alignment alone was promising for complete
phrases but is not safe as a default for partial drafts. R7 evaluates the
existing production anchor mechanism, not a new inference algorithm.

## Fixed protocol
- Reuse R4 real monophonic crops and synthetic rapid sequences, same drafts,
  corruption rates, seed order and original audio features. No parameter tuning.
- Compare no anchors, 2 anchors (first/last), 4 equally spaced anchors
  (including endpoints) with exact timestamps, and corresponding noisy
  anchors (independent deterministic +/-40 ms). Anchor indices use only
  draft length. Reference times at selected indices simulate human input;
  no other reference timing enters inference. Exact note identity is assumed.
- Clip noisy time to >=0; reject nonmonotone anchors rather than silently
  replacing them with oracle values. Report invalid cases separately and count
  as no actionable edits for that mode. Use existing validate_anchors and
  compare_draft, order alignment, same original 100 ms onset tolerance.
- Report correction counts, harm, precision, recall, remaining errors,
  onset-correct matches, unmatched/missing draft coverage, number of anchors,
  and invalid anchor sets. No automatic score modifications.
- Primary candidate 2 noisy anchors vs no anchors: strictly fewer combined
  remaining errors across 25/50%, no extra clean harm or strong false at any
  level, repair recall loss <=0.02 per corrupted level, no invalid anchors
  or dropped draft groups. Other modes descriptive. Require >=40 real notes
  across >=2 tracks. No promotion on reused development data.
- Simulated time perturbation does not model wrong note identification,
  user effort, actual GP rhythm or polyphony. No claims of UI efficiency or
  independent evaluation. No production changes and no new dependencies.
