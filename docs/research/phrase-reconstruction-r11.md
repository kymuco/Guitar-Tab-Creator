# R11 — Phrase Reconstruction: exact alternative alignment evidence

Base: upstream stage 6.10 3af2f55f4b4e9b09525073c28ba6f297551beede. Research-only, no product changes.
Problem: a locally steady pitch can be mapped to the wrong written note.
Hypothesis: near-optimal *complete sequence* alternatives predict wrong
pitch corrections better than chronological review or low periodicity.

Compute min-marginal costs for every distinct mapping of each written
group (unmatched, one observation, adjacent two-fragment merge). Use the
same order-mode graph and weights as align_sequence in 6.10: leading
observations .35, interior skips 1.7, deleted group 2.2, merge .4,
existing match_cost/allowed and merge guard, free trailing observations.
Use forward/backward shortest paths; every mapping cost is the cheapest
complete path containing it. Compare to canonical optimal alignment
and refuse inconsistent cost or mapping. Margin = best different mapping
minus best path cost; no probability interpretation. Deterministic tie
break; retain distinct mappings, not multiple insertion permutations.
Bounds 128 groups/256 observations; unanchored order-only, no timing
overrides or time locks. No mutation, no edit authority. Research module
not imported by application. No new dependency.

Frozen experiment: original R9 first two solo tracks per player, oracle
isolated excerpts, R4 0/25/50% corruption, same seed. Existing 6.10
extract_features and compare_draft, mono-clean without expected_midis
(same as R4); one feature extraction per clip. Score only existing
actionable pitch proposals. For each clip/rate, review budget ceil(25%
of actionable pitch proposals). Rank by smallest alternative mapping
margin, compare chronological (proposal time, event ID) and low
periodicity (minimum across matched observation fragments, tie by time/id).
Count wrong target MIDI captured at equal budget, plus correct proposals
flagged and total wrong/correct. Labels never enter selector. Report by
rate, player, aggregate, alignment-cost parity, timing mismatch >50ms
descriptively (only evaluated against reference). Primary gate: >=100
unique notes, >=4 players, at least 20 wrong actionable proposals,
equal budgets, margin captures strictly more wrong proposals than both
controls and no fewer than chronological at any rate. No tuning or
promotion from this reused development subset; no actual human effort
measured. This does not estimate polyphonic transcription accuracy or
calibrated confidence. Later held-out and user evaluation required.

UI implication only if validated: show "another plausible correspondence"
with a seek link rather than a fabricated confidence score; musician
selects evidence, not path cost. No interface changes in R11.

Test-first: exhaustive tiny DAG paths, tie/merge/skip/empty observations,
parity with production, bounds/cancel, invalid mapping. Hosted CI with
public checksummed archives. No workstation access or private media.

Initial test-only CI 48969687651 stopped at Ruff I001/C408, corrected in 16015efbcabab714d59307768448e7b79d995837. Implementation is isolated from I1; I1 CI 48968527744 passed both OSes, 149 Python each and 24 UI. R11 tests use exhaustive paths; the benchmark uses production compare_draft, exact mapping cost parity and no writes to score. No claim of validated musical benefit before results. Manual review only, no independent security audit.
