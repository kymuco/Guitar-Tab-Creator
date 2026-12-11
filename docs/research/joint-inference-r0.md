# Research R0 — exact chain inference and external evaluation

Independent fork experiment; does not change stages 0–6.9 or production behavior.
Hypothesis: a global width-24 beam can discard the optimum of the existing
first-order fingering objective. Exact k-best dynamic programming retains k
prefixes per ending candidate. Lower cost is not evidence of musical accuracy.

## Protocol (fixed before first execution)

- Compare the unmodified beam24 and exact solver on identical candidate lattices.
- Exhaustive enumeration on small graphs checks correctness; adversarial fixture
  demonstrates pruning. Report objective gap, pitch correctness, exact string/fret
  correctness, answered events, candidate coverage and elapsed time separately.
- Seeds 61211, 61212, 61213; 80 events per seed/condition, no/correct/wrong synthetic
  visual evidence. This is a generated lattice development test, not real audio,
  not an oracle for actual hand detection, and not independent acceptance.
- External aligned cases may be provided via --cases JSON. Each case has id,
  segments (onset_us and candidates, same shape as fusion.py), truth (one label
  {midi,string,fret} per segment). Truth is used only by scoring, not inference.
  Missing events and alignment errors are outside this conditional benchmark.
- EGSet12 external audio smoke: preselected recordings 01, 06, 12, unchanged
  mono-clean DSP without draft or truth as input. Report onset/pitch metrics
  against official annotations, including all annotated notes; polyphony is
  intentionally not removed and this is a domain-stress test for a monophonic
  baseline, not a full tablature evaluation. No video in this dataset.
- No promotion criterion yet. A future held-out audio+video dataset and
  musician time-to-correct experiment are needed before integration.

## Reproduce

CI runs unit tests and both research reports. External cases and downloaded
media are never committed. EGSet12: Pedroza, Abreu, Corey, Roman, DAFx 2024,
https://doi.org/10.5281/zenodo.11406378 (CC BY 4.0). Exact official file checksums
are in the script; SHA-256 is recorded after download. No new runtime dependency.
The external smoke is deliberately separate from the search experiment.

Results are CI artifacts/logs, not invented in this document. Serena/Context7
were not available for this connector-only research branch; existing code was
read directly. No user PC, local application state, or upstream branch touched.
