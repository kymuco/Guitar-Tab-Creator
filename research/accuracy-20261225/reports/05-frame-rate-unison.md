# Guitar Tab Creator — frequency matching at lower frame rates and two-string stress
25 December 2026, Bishkek

## Scope
Repeat the ten previously qualified, synchronized elementary chromatic drill recordings of [Goldstein and Moses, BMVC 2018](https://bmvc2018.org/contents/papers/0978.pdf), [author data](https://shirgoldstein.wixsite.com/shirg/data). No song recordings were obtained. The previously rejected electric_A still fails reference alignment and is excluded. This is a controlled paired sensitivity test, not new performer/song validation. 130 authored note intervals, 1,217 active and 1,046 rest 100-ms evaluation windows, 1,524 emitted position candidates, held fixed between arms; 375 rest windows contain at least one acoustic prediction. Camera mounted to instrument, manually calibrated four/six visual string regions. No end-to-end tab accuracy asserted.

## Frozen comparison
Original 240FPS gray image strips decoded then sampled at 120/60 frames per second before recomputing transverse motion. Alternative averaging of successive 2/4 original strips approximates long exposure (not hardware phone exposure or readout). Fixed prior frequency matching: expected folded fundamental and harmonics, local shift SNR, weight=2, Basic Pitch and TabCNN unchanged. No refitting on these repeated recordings. Common 100-ms evaluation grid, spectral context 100 or 200 ms.

| Arm | Correct positions /1217 | F1 | Prior three validation clips /368 |
|---|---:|---:|---:|
| Audio only |511|37.29%|170|
| Previous visual amplitude at 240 |805|58.74%|272|
| 240 FPS 200 ms |990|72.24%|322|
| 240 FPS 100 ms |971|70.85%|316|
| 120 FPS 200 ms |927|67.64%|309|
| 120 FPS 100 ms |894|65.23%|300|
| 60 FPS 200 ms |877|63.99%|296|
| 60 FPS 100 ms |840|61.29%|285|
| 120 FPS averaged 200 ms |856|62.46%|288|
| 60 FPS averaged 200 ms |747|54.51%|253|

Exactly reproduced prior 240FPS counts (668/849 development, 322/368 prior held-out). At 60FPS sharp subsampling retains 366/479 (76.4%) of the gain over audio alone; approximated long exposure retains 236/479 (49.3%). 10/10 clips improve over audio alone at sharp 60FPS; the long-exposure proxy improves 10/10. Frequency-specific 60FPS matches 877 vs 841 unconditioned spectral evidence. Motion averaging and rate both matter. These proxies do not capture real sensor exposure, rolling shutter, compression, resolution or handheld motion.

## Two strings / same pitch
No suitable public simultaneous technical unison video with aligned reference was identified on the author data page. The following is NOT a recording of two simultaneous strings. To test just the decoder, take two independent actual same-pitch visual score vectors from acoustic_D2/G2, where audio independently proposes that pitch in each recording, and use coordinatewise max. No combined audio or imagery, no synthesizing notes. Eight matching pitch pairs, five quantile-paired windows each (40 correlated stress cases). Threshold on seven prior clips only: maximum exact monophonic detections subject to <=5% false multi among 739 eligible windows; held-out prior three clips 363 conditional windows.

| Rate | Threshold | Dev false multi | Prior validation mono exact | Both positions exactly /40 | Pairs any /8 |
|---|---:|---:|---:|---:|---:|
| 240 | 1.0 (rejected, exploratory) |37/739 (5.0068%)|157/363|3|1|
| 120 |0.70|35/739|158/363|5|2|
| 60 |0.75|35/739|91/363|0|0|
| 60 averaged |0.50|31/739|93/363|2|2|

A clipped SNR threshold alone is not a robust count-of-sounding-strings classifier. The 240 gate misses by a single window, not evidence that 120 is superior. The one-per-pitch assignment in the original method is still a structural limitation. Do not automatically duplicate pitches. A future decoder needs independent evidence for each vibrating string, duration persistence, geometry and mute/press/contact separation. Simultaneous recordings with reference are essential to test sympathetic vibration, real coupling, masking and note onset.

## Decision
Retain frequency-matched optical evidence as a **soft** position prior in research, keeping audio fallback. Not a hard gate; no candidate generation, no elimination of false rest predictions, no product code changes. 120 FPS looks useful, 60 FPS can still contribute if individual string motion is visible and exposure is short. Need actual phone comparison and real two-string controlled drill. A minimal recording protocol: fixed camera close to strings, clean lighting, synchronized original audio; isolate sixth string fifth fret, isolate fifth open, then sound both together, release/mute one while the other sustains, and separately play two different open strings together. Each action a few seconds with silence. Repeat in 60 and 120/240 FPS if the device retains sound. No song needed; uniform half-step-down tuning is fine.

## Reproduction
Archives contain only own scripts, aggregates, camera lane calibration and source URLs, not audio/video/reference note timings/individual predictions. Restore previous archive; use fetch_optical_transfer.py for the named exercises, verify hashes manifest. Install the earlier pinned dependencies and model hashes in reproducibility.txt. Run synchronized_pitch_witness.py for ten qualified keys (override KEYS), synchronized_tabcnn_witness.py with the same keys. Run rate_stress.py per qualified key; then rate_stress.py eval and unison_feature_stress.py. Test command: python -m unittest test_rate_stress test_alias_matching test_vibration_transfer — 23/23 pass.
