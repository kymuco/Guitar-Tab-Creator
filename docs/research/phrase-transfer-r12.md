# R12 — frozen track-level transfer of R11

Frozen algorithm/evaluation: 3238018a087e18eb251d75e9d5ab05a77f36060d, R11 CI 48969858624.
Development: 276 reference notes, 17 clips, six players; 221 actionable
pitch proposals, 109 wrong, 71 reviews; chronological 33, periodicity 42,
margin 43 captured. Primary gate passed, but only one extra error against
periodicity; players 01 and 03 worse than periodicity, 05 worse than
chronological. No broad superiority or human time saving established.

Before reading new annotations: use the third and fourth lexicographic
solo track per each of the same six GuitarSet players (zero-based 2:4).
Exclude all first two development tracks, no substitutions. Reuse R11
extract_features, rank_proposals, evaluate, summarize, R4 oracle isolated
excerpts and corruption policy/seed unchanged. Same public archive checksums;
report exact roster and provenance, including tracks yielding no clips.
No changes to rank weights or thresholds. This is a track-level holdout,
not independent musicians, equipment, or a new dataset.

Primary gate identical to R11: >=100 unique notes, >=4 contributing
players, >=20 wrong actionable proposals; equal per-clip budgets; margin
captures strictly more wrong proposals than both controls overall and
at least as many as chronological at each corruption rate.
Report per-player, per-rate, and paired track bootstrap 95% percentile
interval for difference in wrong captures against both controls (10,000
draws, seed 61901, resample whole tracks, all clips and rates together).
Intervals descriptive, not a new success gate; tracks from same players
remain dependent. All accepted/failed outcomes retained. No promotion,
no policy tuning after holdout; a later external dataset/user study is
required. Not a formal ARA seal or independent reviewer report.

No UI changes; if future evidence warrants integration, show qualitative
alternate correspondence, not numerical confidence or auto acceptance.
No dependencies, no private media, hosted CI only.
