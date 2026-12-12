# D3b — frozen track-transfer validation of D3a

D3a exact revision 611cb4f40bd49027feca08d321fab24a1b68b0c8, full CI 48986412842:
183 Python each OS, 11 browser tests, 2 expected RED and one preexisting
matcher-contract pass in 48986339340. Research run 48986413094:
24 tracks, 1615 reference notes, 1746/1709 predictions, 860/1188 matched.
Baseline/short precision .492554/.695143, recall .532508/.735604,
F1 .511752/.714801, isolated recall .561261/.786486, overlapping recall
.469307/.623762. All five relative gates pass. Absolute precision .80
still fails. All six players improve F1. No polyphonic output proven.

Before inspecting new audio/labels, select fifth and sixth lexicographic
solo tracks of each of the same six players. Exclude first four used in
D0–D3a. No replacements, missing roster fails. These tracks are disjoint
from D3a development, not independent players/equipment/dataset; prior
research elsewhere may have used them. Frozen short-window code,
segmenter, tuning, config, preprocessing, matcher and thresholds; only
roster injection added to the existing evaluate function. Same pinned
archives; reference notes are read after inference. No tuning on results.

Primary gate: 12 tracks, six players, >=100 reference notes, F1 gain >=.02,
precision and isolated recall noninferior, every player's F1 no worse
than baseline minus .03. Separately report .80 precision and .70 isolated
recall product targets. Paired whole-track bootstrap 10,000 draws, seed
62012, percentile interval for micro-F1 difference, descriptive only.
Report all results and exact roster. No automatic product promotion;
external recordings and real musician acceptance still required.
No new runtime deps or production UI/API/GP changes. UI principle:
one recording-first flow, advanced recognition parameters hidden.
Manual differential review, no independent security audit or visual test.
