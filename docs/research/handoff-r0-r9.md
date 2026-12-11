# Research and workstation UX handoff

## Scope and recommendation

Base: 8203bdacf052f93ea967518772de062549531846 (upstream main as
observed on 2026-12-11). Work is isolated in research/joint-inference-v0
on the fork; no production algorithm promotion, new runtime dependency,
private audio, source GP changes, or database migration.

The research series tests hypotheses rather than assuming improvements.
Keep the current production inference. The most immediately useful changes
are manual synchronization and review ergonomics. Prefer a separate UI-only
integration PR if maintainers do not want the experimental modules or CI
downloads in the production branch.

| Stage | Evidence / decision |
| --- | --- |
| R0 exact k-best | Exact search lowers cost in 3/9 synthetic cases; no reliable musical improvement. Research only. |
| R1 reliability | Short windows improve rapid isolated-note detection; strong wrong audio defeats reweighting. No promotion. |
| R2 adaptive windows | Offset metrics worse than fixed short windows; no promotion. |
| R3 track holdout | EGSet12 9 tracks: short-window pitch/onset F1 0.527 vs 0.512; offset F1 0.373 vs 0.241. Correlated dataset, not independent performers. |
| R4 draft correction | Short window worsens real-draft correction errors despite synthetic gain. |
| R5 consensus | Harm reduced but too many correct repairs lost. |
| R6 full-phrase alignment | Global alignment promising; rank gate failed. Full coverage assumption matters. |
| R7 sparse anchors | Two noisy anchors passed EGSet12 gate; four exact exploratory improvements. |
| R8 anchor diagnosis | EGSet12 recall 61/66, false alarms 24/264; synthetic failures. |
| R9 GuitarSet | Six performers, 17 oracle monophonic clips, 276 notes; all three primary gates failed. No algorithm promoted. |

R9 exploratory comparison, across clean, 25% and 50% corrupt drafts
(aggregate repeated conditions, not independent notes):

| Mode | Residual errors | Harm to correct notes |
| --- | ---: | ---: |
| Baseline | 172 | 84 |
| Global baseline | 140 | 61 |
| Global short | 130 | 62 |
| Four exact anchors | 122 | 36 |
| Four noisy anchors | 135 | 49 |

R8 on GuitarSet: recall 82/102 (80.4%), false alarms 131/408 (32.1%).
Do not use this classifier to delete or automatically reject user anchors.
Human identity/timing simulation, oracle excerpt selection, synthetic pitch
corruption and single-note segments limit external validity. No claims of
actual GP transcription accuracy, polyphonic or multimodal acceptance.

## Workstation changes

- Numbered waveform anchors, direct seek, input validation and explicit
  time editing with revision scope and undo.
- View-only waveform zoom, pan and 10/100 ms cursor controls. Cached peak
  resolution is unchanged.
- Explicit range boundary capture, duration, reset, seek and validation;
  loop start seeks within the saved range. Playback remains frame-driven.
- Proposal summary, filters and visible blocked states; original fingering;
  one-at-a-time navigation and optional pre-attack seek. No automatic edits.

Production files touched: apps/web/src/{main,Waveform,AudioReview}.tsx and
style.css; browser regression tests in tests/e2e/audio-review.spec.ts.
UI changes start at bbfc7e0663bca0bfabbba631b78b6c15333e1dcd after
R9 commit 2a448bcf32064a9301b771ec5bf8abaa9bd32fcb.
If extracting UI-only changes, review the diff between R9 and the current
head and copy only the four UI files, the test, and appropriate docs; verify
on upstream base independently. Do not merge research code into production
by accident. No dependency changes.

## Verification and remaining acceptance

- R9 CI 48834439803: 60 research tests, all 12 workflows succeeded,
  independent GuitarSet experiment executed. R9 primary gates failed as
  scientific outcomes, not infrastructure failures.
- Smart Review CI 48842368098: 190 Python checks on each OS, 13 browser
  checks, Windows installed-runtime smoke, all 11 workflows succeeded.
- Navigator CI 48844429862: 190 Python checks per OS, 13/14 browser
  checks. Mocked multi-proposal scenario passed; real-analysis smoke
  assumed pitch first in mixed category. Corrected test selection in
  handoff revision. Final CI pending at publication.

Maintainer acceptance: final green CI for exact head; human visual and
keyboard review at desktop and mobile widths; real media and GP playback/
export review; actual musicians' task completion and timing accuracy.
Serena, interactive Playwright MCP, Context7 and DevTools not available
for these changes; ordinary source inspection and hosted CI used.
Research workflows fetch pinned public datasets (R9 path-filtered);
consider keeping heavy research jobs separate from normal UI changes.
Do not mark full 6.12/6.13 accepted or distribute binaries based on this
handoff. No merge or upstream PR created.
