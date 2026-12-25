# Guitar Tab Creator — реальное audio+video и адаптивный поиск аккордов

2026-12-24. Лабораторный прототип. Репозиторий не изменён, PR не создан. Цель — повысить правильность пары струна/лад, сохраняя альтернативы и не делая геометрию абсолютным запретом.

## 1. Реальная совместная проверка

Источники: [GuiFiR](https://github.com/kmu-ee-ailab/guifir_dataset), [Spotify Basic Pitch](https://github.com/spotify/basic-pitch), [TabCNN GPFX ONNX](https://huggingface.co/cstr/tabcnn-onnx). Архив GuiFiR SHA256 `fb41df99e239a2aaa4a2f1cb1ff00083494c6702c5289d40827e2f60ebc1ff59`. Basic Pitch graph SHA256 `2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec`, adapter from pinned Guitar Tab Creator `db77b7ccf1595fbadf21e0455b41f7887deb03b3`; checkout read-only. TabCNN graph SHA256 `8d9ce59157bdab37fb4816d32d7f29f3da0cdbf3c7876707c819af4d1f88e6b7` at HF revision `886ead7d8b67db58503bd79f80781724dd33dd60`. No model training here.

* Dev: 6 val clips without capo, 75 sparse frames, 98 annotated notes, title-proxy groups distinct from test. Test: 16 no-capo clips, 344 frames, 469 annotated notes (253 single-note frame notes, 216 in chord frames). Exclude first calibration frame and negative frame indices; use 29.8–30.2 fps. Same corpus as earlier research, not pristine external test. Labels include sparse active-pick frames, not every audio event. No absolute latency/drift calibration performed.
* Actual inference: audio decoded at 22050 Hz; Basic Pitch predicts onset/pitch/duration with no note labels. TabCNN predicts position posterior per frame; all playable positions of each pitch (fret 0–22) kept. MediaPipe actual hand tips every 3 frames; guitar initialized from four known corners at first available annotated frame, then tracked from pixels (no future board labels used). Map to longitudinal fret range and fingertip coordinates. Use nearest video region within 120 ms, or union of available observations within 300 ms if no close one. No visual data = same audio costs. Range penalty and tip penalty bounded; open string not penalized; all candidates remain. Group attacks within 65 ms and optimize one fret per string if feasible. No claim of 3D/physical contact/force measurement.
* Select source (BP default, BP short, BP default+short corroborated by TC) and geometric weight / tip weight / a confidence lock / simultaneous assignment on dev. Evaluate a frozen selection on test. Dev winner short BP + TC posterior, range weight 1.5, tip weight 1.0, joint assignment True, confidence threshold 1.1 (effectively disabled except unique feasible positions). Dev best audio 41/98 exact, AV 43/98. A hard confidence lock at .65 was worse on test; no claim that the final system always knows when the video is wrong. Both arms selected the same short BP event source. All 1,412 predicted events retained (4,806 playable candidate positions). Match each sparse reference to at most one predicted event of same pitch within ±100 ms, time-nearest minimum cost. Position measured on the same mapping, not maximized using correct fret. Cannot compute full transcription precision/F1 because most audio events have no exhaustive sparse label.

| Method (test) | Pitch hits | Exact string/fret | Fully matched annotated frames |
|---|---:|---:|---:|
| BP default+TC, audio only | 385/469 | 291/469 | 206/344 |
| BP short+TC, audio only (dev winner) | 397/469 | 286/469 | 202/344 |
| Same audio + coarse fret region | 397/469 | 345/469 | 244/344 |
| Same audio + tip evidence only | 397/469 | 332/469 | 233/344 |
| Same audio + region and tips (dev winner) | 397/469 | 358/469 | 252/344 |
| Combined, no joint string assignment | 397/469 | 357/469 | 252/344 |
| Combined, strong audio confidence lock .65 | 397/469 | 338/469 | 235/344 |

Paired comparison on same 397 pitch-matched notes: 284 both correct, 74 fixed by audiovisual fusion, 2 regressed, 37 both wrong. Improvement +72 exact pairs, from 72.04% to 90.18% conditional on matched pitch; absolute sparse-reference hit rate 60.98% → 76.33%. Single-note frames 160/253 → 197/253. Chord-frame notes 126/216 → 161/216. 72 reference pitches were not matched at all. This is real uncalibrated acoustic model + initialized video on the same recorded inputs, NOT the 98.27% calibrated inverse-chord condition nor comparison against Yuki 78/90.

Negative/timing controls with fixed identical source and weights: visual shift +300ms: 353 exact; +2s: 317; -2s: 331. Correctly aligned wins; residual gain under large shift could reflect stable hand positions within clips; shifted video is not wholly independent negative control. Need new guitar/performer and pitch onset/duration tests. Frame matching used 30 fps nominal timestamps; tracking used actual FPS near 30.

## 2. Separate calibrated inverse acoustic experiment — adaptive region

[Guitar-TECHS](https://guitar-techs.github.io/), frozen HF mirror revision `4448053ced18e67a9f66bfab47ac2de3cc0b4521`. Reuse dev 225 groups/674 notes and test 224 groups/874 notes, stable windows chosen using oracle time and known tuning. Individual same-player string/fret templates. No video for these recordings; we simulate a region observed with error from nonzero reference frets ±1 with additional offsets. Open strings always in candidate pool. Use actual recorded sound, not synthetic audio. Metrics are exact string/fret F1.

Attempt A: choose narrow/expanded2/expanded4/full based on unconstrained residual relative to full. Dev chose tolerance .1. Test mean across five shifts 0/±2/±5 =73.89%, compared to narrow 41.14%, plus2 58.59%, plus4 78.22%, full 60.41%. Residual alone is not a good adaptive gate; it loses quality even compared to fixed wide search. Do NOT promote this method.

Attempt B: enumerate plausible fret intervals of width 3,5,7,9 plus full board, always permit open strings. For each interval, estimate calibrated multi-window NNLS, choose max supported fret per string above .25; refit selected notes to measure residual with same cardinality restriction. Positive ridge 1e-7 in the Gram computation for numerical stability. Score each hypothesis: refit residual + α×mean distance of selected frets outside observed region + β×number of notes. Entire interval scan can find a solution outside wrong visual region, no hard filter. Dev grid picks α=.02, β=.03; mean dev over 0, ±2, ±5 and missing =75.20%. Test:

| Simulated offset | Adaptive A | Scan B | Full board prior |
|---|---:|---:|---:|
| 0 | 88.01% | 91.03% | 60.41% |
| -2 | 82.35% | 91.42% | 60.41% |
| +2 | 71.33% | 88.43% | 60.41% |
| -5 | 78.82% | 88.14% | 60.41% |
| +5 | 48.92% | 74.01% | 60.41% |
| Missing region | 60.41% | 83.05% | 60.41% |
| Mean 0,±2,±5 | 73.89% | 86.61% | 60.41% |

Audio-only Scan B gives 730/874 correctly located notes, 154 extras, 144 missing, 142/224 fully correct chords, F1 83.05% vs original full-board NNLS F1 60.41% (23 whole chords). This suggests local playable hypotheses help even without a camera. Large +5 errors still harm versus absent region; 98.27% oracle coarse region prior remains better on its different exact geometry condition. No audio+video measured together for this inverse-calibrated scan; one real simultaneous AV model in section 1, one separate calibrated chord solver with artificial geometry noise in section 2. Must collect a single recording with calibration + actual hand/video + note events, run both modules end-to-end, compare same frozen Yuki recordings, then choose integration. Keep disputed hypotheses and open/muted string distinctions.

## Reproduce

No private photos, raw dataset, model weights, or per-event ledgers included. All result JSONs aggregate. For AV in `av/`: obtain original public GuiFiR archive (official dataset repository links), ONNX models pinned above, `../user_guitar/hand_landmarker.task` (public MediaPipe model), and upstream snapshot under `upstream/`. Python3.12, numpy, scipy, OpenCV video decoder, MediaPipe tasks, ONNXRuntime 1.23.2, librosa 0.11.0, ffmpeg/ffprobe. `python prepare_joint.py`, `python joint_vision.py`, `python joint_bp.py`, `python joint_tc.py`, `python joint_decode.py`, `python joint_controls.py`. `python -m unittest -v test_joint_decode.py` verified 5/5: absent vision, candidate retention, distinct strings, open strings, time-window fallback. For chord experiments in `chords/`, `python fetch.py`, `OPENBLAS_NUM_THREADS=1 python adaptive_region.py`, `OPENBLAS_NUM_THREADS=1 python scan_regions.py`. No remote write. 
