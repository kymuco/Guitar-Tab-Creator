# D3c — use the validated short-window candidate in the draft CLI

Base D3b 5e15f9526515431bc136993ed900eb2f4e4ed2af; D3a and D3b passed their relative gates on disjoint
tracks from the same six GuitarSet players, absolute precision target .80
still unmet. D4a added 62 predictions and only 11 matches, F1 fell .714801
to .708210; do not enable it. This branch is an experimental integration,
not automatic promotion into the application.

Explicit `--recognizer short` uses frozen short_window_observations with the
same mono-clean config and baseline-derived preprocessing/flux as D3a/b.
Default remains baseline. Both grid suggestions and export use selected
recognizer and disclose its identity in JSON. No DSP threshold changes.
D1 grid, provisional fingering, GP round-trip gate, exclusive publication
and read-only input remain intact. D2 still requires explicit BPM for export.
No new dependencies, external service, network or UI changes.
Synthetic WAV CLI test checks actual output via existing GP adapter,
unchanged source, refusal to overwrite and no-output grid suggestion.
No real musician or independent Guitar Pro verification implied.

Future UX: one recording-first entry, understandable progress and errors,
advanced recognizer only in experimental settings, no false confidence.
Do not add a UI before the actual creation path is verified.

Usage after repository setup:
`uv run python -m tab_refiner.research_draft_export recording.wav --suggest-grid --recognizer short`
`uv run python -m tab_refiner.research_draft_export recording.wav draft.gp --bpm 120 --recognizer short`
Use actual selected tempo and explicit origin when needed. Only mono PCM16
44.1 kHz WAV, 0.1–120s, 4/4, provisional monophonic draft. Unsupported or
colliding events block export. No claim that all real recordings export.
Manual differential review of CLI only; no independent security audit.
