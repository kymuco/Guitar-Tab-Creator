# R5 — correction reliability, fixed development experiment

R4: short YIN improved synthetic corrections, but real corrections failed the
gate. Do not promote R1 or R2. R5 tests a conservative proposal filter and
diagnoses alignment errors. No production changes.

## Fixed policies
- Original baseline and short: exact R4 pipeline and fixtures.
- Strong-only control: retain baseline actionable pitch proposals only when
  existing pitch_status is strong_audio.
- Consensus: retain only original actionable pitch proposals when short has
  an actionable proposal for same event and same target MIDI, both have exactly
  one matching event and one unique observation not shared with another event,
  onset difference <=50ms and overlap >=50% of shorter matched duration.
  Do not add, reactivate, upgrade, or change pitch/fingering. Preserve non-pitch
  proposals; blocked pitch proposals remain visible for review.
- Onset diagnostic (evaluation only): among wrong actionable proposals,
  classify as shared/missing observation, onset mismatch >50ms, or onset
  consistent but wrong pitch. These are proxies, not causal attribution.
  Use reference times relative to crop, never pass them into inference.
- Same R4 real crops and corruption, synthetic rapid controls, same seeds.
  Development reused; not independent validation. Compare per corruption rate.
- Practical gate on real data: consensus reduces total remaining errors
  across 25/50% levels vs baseline, never increases clean harm at any level,
  reduces combined harmful clean edits by >=30%, repair recall loses <=0.10
  absolute per corrupted level, and strong false edits do not increase.
  Report strong-only tradeoff and synthetic separately. Require >=40 notes
  across >=2 tracks. No promotion even if passes: need independent audio/video
  and actual user draft validation.
- Two correlated YIN windows are not independent witnesses. Consensus is
  heuristic agreement, not calibrated probability or guarantee of correctness.
