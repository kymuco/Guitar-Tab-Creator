# D4c — temporal joint pitch decoding, full-track feasibility

D4b 6be097f764ccab60072b07e6e9c92afce2f8bf94: 202 Python each OS, 11 UI, 9 expected RED/green.
D3c 3d81b964: 187 each OS, 11 UI, actual synthetic WAV CLI GP output
and collision refusal. S1 82883aac: 196 each OS, 11 UI; corrected
impossible fixture, independent exhaustive oracle passed.
Upstream 6.12 da05eda includes I1 PR #2 merge 932e50e; no repeat PR.
Research stays isolated from production and the 6.12 delivery.

D4c freezes D4b joint frame scorer unchanged. Mono 44.1 kHz PCM,
resample to 22050 Hz, DC remove; 2048 Hann window, 8192 FFT, hop
440 (approximately 20 ms), D4a peak extractor unchanged. Up to 64
strongest spectral peaks, deterministic amplitude/frequency order.
At each frame retain D4b top five pitch sets plus silence (score 0).
Exact Viterbi-style dynamic programming over these *truncated*
hypotheses maximizes sum(frame scores) minus .20 per pitch entering
or leaving, including initial/final silence. No invented hypotheses,
empty frame forces silence. Deterministic tie by state iteration order.
Convert each contiguous pitch run >=3 frames to an event at frame-center
boundaries clipped to input duration. No reattack inference, offset
refinement, tuning adaptation or real string identity. No GP writes.
Local simultaneous string feasibility is checked by D4b, not global
string continuity (S1 integration still open). No claim of all-six-string
transcription; maximum three pitches per frame. Bound 120s and 6100
frames, each <=5 nonempty hypotheses, <=6 states. No new dependencies.

Frozen comparison on all 24 D3a full development recordings; no oracle
crops, reference labels read only after both predictions. Baseline is
frozen D3a short-window, exact counts 1709 predictions/1615 refs/1188
matches. Joint method replaces rather than augments primary events.
Same 50ms one-to-one pitch/onset matching, report precision, recall,
F1, isolated/overlapping recall, per-player metrics and diagnostics.
Gate: exact baseline reproduction, F1 gain >=.02 absolute, precision
>= baseline -.02, overlap recall gain >=.05, isolated recall >= baseline
-.03, no player F1 loss >.03. No tuning on results; no automatic promotion.
Absolute .80 precision/.70 isolated recall targets reported separately.
This is developmental comparison, not independent validation. Real
musician benefit not measured. Synthetic PCM test is only feasibility.
Manual differential review: pure local bounded inference, no write
authority, no external service. UI later: one recording-first flow,
surface actionable ambiguity instead of confidence percentages.

Test-only revision 1fd1c2b633f14a0f39655a4458bcf35a28485299. The decoder is exact only over available top-five frame alternatives. Real-track evaluation is required. No changes to the frozen frame scorer or D3a baseline.
