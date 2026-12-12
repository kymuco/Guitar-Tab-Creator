# D3a — full-recording short-window transcription ablation

D2 frozen base abf10a9cba07c70e97f702f04436f0c6c6e6c835, CI 48983826424: 180 Python each OS and
11 UI, ten new tests RED/GREEN. D0 real-track evaluation 48983826396:
860/1615 matches at 50ms pitch+onset, 983 at 100ms same pitch,
1131 at 50ms ignoring pitch; 1746 playable predictions. These are
alternative maximum-cardinality matching counts, not a causal partition.
The bottleneck is note detection, not GP serialization.

Hypothesis: the already implemented R1 short-window YIN (2048 samples
at 22050Hz, approximately 93ms vs 186ms) improves full-track draft-free
note F1 without sacrificing precision. Port the exact existing R1
research module from 2a448bcf32064a9301b771ec5bf8abaa9bd32fcb,
no retuning or harmonic mode. Use corrected D1 segmenter for both.
Same mono-clean config, input PCM, tuning, hop, baseline-derived channel,
normalization, RMS and flux (baseline stores rounded flux; disclose).
No production algorithm changes; no new dependencies. Do not mutate
the baseline or pass reference labels to the extractor.

Compare 24 fixed full GuitarSet tracks used in D2, all annotations,
including overlap. No oracle crops. Report raw counts and original
50ms pitch+onset precision/recall/F1, isolated and overlapping recall,
100ms same pitch and 50ms onset-only matches for each variant.
Report per-track/player and wall-clock extraction time (descriptive,
short mode incremental cost vs baseline, not fair standalone timing).
Primary development gate: baseline counts exactly reproduce D2
(1746 predictions, 1615 reference, 860 matched, 623 isolated matched,
237 overlapping matched), F1 improves by >=0.02 absolute,
precision not lower, isolated recall not lower, and no player's F1
drops by more than .03. No selection on held-out data, no automatic
promotion; follow with genuinely independent evaluation if promising.
D0 target remains precision >=.80 / isolated recall >=.70. Passing
relative gate does not imply meeting absolute product target.

Tests: actual tone, silence, unchanged baseline and one-to-one
matching. Separate research branch, full hosted CI and checksummed
public archives. No UI work; future UI should keep uncertainty visible
without exposing DSP knobs. Manual bounded review, not independent ARA
seal or security audit. Upstream 6.11 is independent; no changes to PR #2.

Test-only baseline d92a4496a235d6405af6724758a0c79af54de7db. Ported R1 verbatim; new runner invokes it without harmonic mode. D2 extraction and matcher unchanged. Exact baseline reproduction required before interpreting relative results. Full CI pending.
