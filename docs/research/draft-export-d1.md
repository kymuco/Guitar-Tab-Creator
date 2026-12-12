# D1 — first actual draft from a recording

Goal: eliminate the mandatory GP input, not claim perfect transcription.
Research branch only; no server route or application changes. Stage 6.10
DSP, D0 measured candidates, fixed user-supplied 4/4 tempo and origin,
sixteenth-note grid. Mono WAV, 44.1kHz input after existing PCM decoding.
All valid playable observations, including uncertain ones, become
provisional notes; enumerate possible fingerings and choose the lowest
relative fret (tie: highest string). This is an explicit heuristic, not
observed string identity. No inferred meter, tempo, polyphony or techniques.
Quantize starts/ends nearest sixteenth; min one tick; shorten overlapping
durations to next start and report it. Collision of quantized attacks,
pre-origin events, unplayable pitch, empty score or excessive size blocks
export instead of silently omitting notes. Padded last bar, explicit
sixteenth rests and ties. Preserve evidence and quantization residuals in
JSON report, emitted on stdout. GP is marked provisional. New output only:
never overwrite any path, no existing project modifications. Reuse the
existing alphaTab semantic round-trip gate and independent reimport checks.
No new deps, no network, no private media in CI. CLI proof of concept, not
yet UI or accepted release. Future entry: Record -> Draft -> Review -> Export.

D0 evaluation failed at candidate validation, before any reported track.
The exact rejected field is unknown from its generic error. Source inspection
found a separate demonstrable flaw: a flux peak later than the final voiced
frame can make onset >= offset. New regression covers this; research
branch limits candidate peaks to the observed segment end, leaving other
DSP thresholds unchanged. Rerun D0, disclose changed segmenter; if another
field fails, retain diagnostics rather than dropping data or tuning the gate.

Tests: short-segment onset, grid gaps and repeated attacks, cross-bar ties,
collision/unplayable refusal, real synthetic PCM -> GP -> reimport with
no original draft. Full existing hosted CI. Manual differential review only.

## CLI candidate
After normal repository setup, run from the research branch:
`uv run python -m tab_refiner.research_draft_export recording.wav new-draft.gp --bpm 120`
Supply actual tempo, optional --origin-us, --tuning, --capo and --frets.
Mono PCM16 44.1 kHz, 0.1–120 seconds. Existing file refused by exclusive
hard-link publication. Read-only source, no external requests. Import result
into the existing editor after checking JSON residuals and provisional notes.
D0 re-evaluation runs on D1 with new algorithm identifier; generic original
validation failure is not yet diagnosed. No quality result assumed.
