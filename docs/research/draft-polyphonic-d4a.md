# D4a — conservative second-voice spectral evidence

D3b frozen head 5e15f9526515431bc136993ed900eb2f4e4ed2af, CI 48988271686: 186 Python each OS,
11 UI; research 48988271645: 12 distinct tracks, 968 references,
baseline/short 462/687 matches, F1 .451613/.686314, precision
.428571/.664410, isolated recall .52/.7616; paired track interval
[.179886,.289313], all relative gates pass, precision .80 still fails.
Same six players and corpus, not external validation.

D4a tests a qualitatively new capability, not a replacement for D3a.
Freeze D3a primary observations. While exactly one primary is active,
extract Hann-windowed spectrum (2048 samples at 22050 Hz, FFT 8192,
hop 220). Use local peaks with amplitude >= .12 and prominence >= .02
of maximum. Convert measured peak frequency to nearest MIDI within
35 cents; require playable pitch, distinct possible strings with primary,
fundamental and second harmonic (>=.25 of candidate fundamental).
Veto both peaks if explained by first eight primary harmonics within
35 cents; also veto candidate when primary is an integer harmonic of it
(2..8, within 35 cents). These conservative rules deliberately abstain
on octave/other harmonic ambiguity; not proof of string identity.
Select strongest fundamental among admissible candidates, at most one
secondary per frame. Require eight consecutive frames of same pitch,
clip to primary interval and input length; no inferred repeated attack
within a stable run. No editing, no GP export or new dependency.

Development comparison: same 24 full recordings D3a, all annotations,
same one-to-one pitch+onset tolerance 50ms. Baseline short unchanged,
augmented = union of short and secondary events, no primary removal.
No labels in inference. Report F1, precision, recall, isolated and
overlapping recall, count of additions and incremental matches,
per-player metrics. Gate: exact D3a primary counts 1709 predictions,
1615 references, 1188 matches; augmented F1 >= primary + .02,
precision >= primary -.02, overlapping recall >= primary + .05,
no player's F1 lower by >.03. No tuning after results, no promotion
on development data. Even passing does not prove full chord recovery.
No UI additions; future simultaneous notes need separate evidence
and explicit fingering uncertainty. Manual security review: bounded
120s mono PCM, validated primary times/tuning, no external I/O.
Synthetic PCM tests are feasibility only.
