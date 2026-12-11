# Research R1 — evidence reliability (pre-registered development protocol)

Follow-up to R0. Exact search lowered heuristic cost but not musical error.
Do not change the production audio, fusion, proposals or API.

## Hypotheses
H1: strong periodic audio whose best pitch candidates all contradict a hand
range should discount that range. Use a fixed heuristic, not a calibrated
probability. Weak audio may benefit from correct video; wrong strong audio can
be harmed by discounting video, so explicitly measure that counterexample.
H2: a shorter YIN analysis window can reduce smearing of rapid notes; a bounded
harmonic support term may help or hurt octave ambiguity. Compare separately.

## Fixed evaluation
- Actual production candidate_states and exact_paths, same generated musical
  events and draft/audio corruption across visual conditions. Seeds 61301,
  61302, 61303. Visual modes absent, correct, wrong, intermittent. Audio modes
  correct strong, octave wrong strong, octave wrong weak. No labels used in
  inference; oracle ranges are simulated, not independent real-video evidence.
- Report counts (all events), exact pitch/string/fret, unanswered, coverage and
  discount frequency. No pooling that hides harm on wrong strong audio.
- Audio: same pinned EGSet12 subset as R0, now development (not held-out);
  baseline and two short-window variants on identical PCM. Also generated
  clean rapid sequences and weak fundamental sequences. Compare pitch-onset
  and pitch-onset-offset F1 with unchanged evaluator. No tuning on results
  within this run. All notes including polyphony counted.
- No promotion threshold until independent real audio+video validation.
- CI success means tests and experiments ran, not that hypotheses passed.

The implementation is isolated; no runtime dependencies or external AI calls.
GitHub-hosted CI only. No changes to main or upstream.
