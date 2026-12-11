# R3 — frozen track-level evaluation, no new inference model

R2 passed its development onset criterion but lost offset accuracy versus R1.
Do not tune or add another model before checking transfer.

## Locked protocol
- All nine EGSet12 v1 tracks not used in R0–R2: 02,03,04,05,07,08,09,10,11.
  Same performer/instrument/dataset as development, so track holdout only,
  not independent artist or domain validation. Original checksums from
  https://zenodo.org/records/11406378 (CC BY 4.0).
- Freeze original baseline, short YIN, adaptive R2, conservative R2 as of
  6b5fafab9f193c5fbb302f98ecc797600dcf26c1. No truth at inference.
- Use mono-clean defaults for all four, no draft, no video. Count all
  annotated notes, including polyphony; score onset + pitch (50 ms, 0.5
  semitone) and additionally offset (max(50 ms, 20% true duration)).
  Match one-to-one, maximize valid match cardinality before minimizing
  onset distance. R3 corrects the fixed invalid-pair penalty in old scorer;
  R3 comparisons use this same new scorer for all modes.
- Report micro F1, precision, recall, per-track wins/ties/losses, and recall
  separately for reference notes with >10 ms overlap with another note and
  other notes. Strata use global pitch/onset matching, not sliced predictions.
  Report paired bootstrap 95% percentile intervals on micro F1 differences
  resampling tracks (10000 samples, seed 61501); descriptive, not proof of
  population generalization with one performer and nine tracks.
- R1 candidate gate: short improves aggregate pitch/onset and offset F1
  over baseline, wins pitch/onset on >=5/9 tracks, no track loses >0.05 F1.
- R2 preference gate: adaptive improves either aggregate metric by >=0.01
  versus short and neither decreases, no track loses >0.05 onset F1.
  Conservative variant descriptive only. CI success != scientific gate pass.
- No production promotion even if gate passes. Follow-up must measure actual
  draft correction and use separate artist/device data. No new runtime deps.

Data attribution: Pedroza, Abreu, Corey, Roman, DAFx 2024,
"Leveraging real electric guitar tones and effects to improve robustness in
guitar tablature transcription modeling." Dataset DOI 10.5281/zenodo.11406378.
