# R9 — frozen cross-dataset transfer

R8 passed the aggregate EGSet12 diagnostic gate (61/66 detections, 24/264
false alarms), but not all corruption strata or synthetic rapid conditions.
R6 global (without rank) and R7 sparse anchors are promising exploratory
candidates. No production promotion.

## Protocol locked before evaluation

Use GuitarSet v1.1.0, DOI 10.5281/zenodo.3371780, original mono-mic and
annotation archives with published MD5. GuitarSet acoustic recordings have
six players; unlike EGSet12, this is a different dataset/instrument domain.
Choose the first two lexicographically sorted solo track IDs for each
player 00..05, using filenames only. Do not substitute tracks based on
performance or excerpt availability. Original published annotations, including
any known errata, are not silently corrected. Report selected IDs, skipped
tracks with no eligible excerpt, per-file SHA-256 and archive hashes.

Apply existing R4 excerpt rule (up to two longest contiguous strictly
nonoverlapping runs of >=8 notes, max 32, standard guitar MIDI range) and
crop boundaries; no reference timing in alignment except simulated anchors.
Report actual performer coverage. This is an oracle monophonic subset,
not full GuitarSet or arbitrary polyphony.

Reuse frozen R6/R7/R8 evaluation functions, all corruption rates, seeds
and parameters unchanged, including R1 short-window and R6 rank exploratory
comparisons. Run on original mono microphone PCM. R6 global_baseline is
the primary alignment candidate: strictly fewer remaining pitch errors at
25/50% combined, no extra clean harm or strong false suggestions at any
rate, recall loss <=2 percentage points per corrupted level. R7 two_noisy
and R8 leave-one-out use their preexisting gates without tuning. Require
>=100 unique reference events across >=4 of 6 players for all R9 gates.
Report per-player summary and per-rate metrics; no pooled result may hide
a failed stratum. R8 aggregate gate unchanged; also report worst stratum.
No claims about actual human clicks, real user drafts, visual evidence,
or independent users' acceptance. No production changes.

Source: Xi, Bittner, Ye, Pauwels, Bello, GuitarSet: A Dataset for Guitar
Transcription, ISMIR 2018. https://zenodo.org/records/3371780.
CI downloads only two public archives; no private media, no new dependency.
