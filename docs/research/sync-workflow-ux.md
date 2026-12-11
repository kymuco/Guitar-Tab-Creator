# Synchronization workflow UX — targeted follow-up to §22 stage 6.12
R9: none of the primary R6/R7/R8 gates transferred fully to GuitarSet
(276 notes, six players, 17 excerpts). Four exact manual anchors were
exploratory: remaining errors 172 to 122; clean harm 84 to 36 across three
corruption rates. Four noisy anchors 135 remaining, 49 harm. These are
simulated manual inputs, not measured usability or production acceptance.
Do not integrate research DSP, full-phrase alignment or anchor classifier.

This change uses only existing manual sync command and state. Saved anchors
appear on waveform with numbers, list supports direct seek, form shows
selected note beat and cursor capture as explicit actions, rejects blank,
negative, duplicate and nonmonotone input before submission. Server remains
authoritative; no change to storage, locks, analysis, GP export or revision
checks. Existing undo and reopen retained. UI regression added to existing
audio-review Playwright suite. Verification via existing hosted CI; no local
PC or interactive Playwright MCP/Serena/DevTools available. Not full stage
6.12 acceptance. No claim of measured user efficiency.

## Follow-up: edit existing anchor time
Previous CI 48836838411: 190 Python tests passed on both platforms; Linux
browser suite 10/11, new scenario timed out awaiting audio. Its setup lacked
the GP-ready assertion used by preceding tests; fixed that suspected race.
Windows matrix job was cancelled after Linux failure. This is not yet a
verified explanation until a successful rerun.
Editing preserves the existing rational beat exactly, changes only time with
one sync command and one undo entry; duplicate/nonmonotone validation excludes
the edited anchor. Cancel performs no write. Edit mode is scoped to project
and revision and resets when selecting another note. New assertions cover
invalid time, cancel, edit persistence, unchanged GP payload and undo.

## Precision navigation follow-up
Previous revision ffd1247 passed all 11 workflows (CI 48838444936: 190 Python
checks per platform, 11 browser checks, Windows installer smoke). Add local
waveform viewport zoom 1–32x, bounded pan, explicit recenter, 10/100 ms
cursor nudges via buttons and keyboard, Home/End, pointer-cancel handling.
Waveform uses existing cached peaks and project clock (offset/scale/audio
start); no new peak resolution, DSP or timing evidence. Zoom is view-only,
not the stored analysis range; seek/pan/zoom do not issue commands. Drag
still sets a range only above the existing 120 ms threshold and 6px gesture
threshold. Regression test checks nonmutation and precision controls.
Manual visual/physical timing validation not done; CI only. No promotion of
research algorithms and no dependency changes.

## Phrase range editor follow-up
Precision navigation revision 8a48df7 passed all 11 workflows (CI
48839660947: 190 Python tests per platform, 12 UI tests, Windows packaging).
Add cursor capture for each range boundary, draft duration, local validation
matching server bounds (0 <= start < end <= 600 seconds), reset and seek to
saved boundaries. Draft inputs do not commit until explicit Apply; unchanged
Apply is a no-op. Existing waveform drag continues to commit as before.
Starting repeat playback outside the saved range seeks to its beginning.
Handled waveform key events no longer propagate into global frame shortcuts;
focused native buttons retain their keyboard activation. Existing frame-based
loop remains approximate, not sample-accurate. New browser test covers draft
nonmutation, validation, persistence, seek and undo. No backend/algorithm
changes. Hosted CI only, no local device or interactive visual verification.

## Smart review overview follow-up
Prior CI 48841353091: 190 Python checks passed per OS; new range scenario
passed, existing workstation test failed strict locator matching because
capture button aria-labels duplicated prefixes of existing input labels.
Renamed button accessible names, retained original test unchanged and updated
only the new test to select the renamed controls. Windows was cancelled by
matrix fail-fast. Full verification remains required.
Review overview presents actionable, blocked and decided pending/decision
counts, explicit stale warning, clickable filters, visible count, empty state,
original string/fret, and blocked explanation. Counts are proposal records,
not distinct notes or calibrated correctness. No automatic acceptance, new
scoring, or backend changes. Existing explicit fingering and stale gates
unchanged. Extended existing browser regression for filtering and decision
counts. No interactive visual test; hosted CI only.

## Focused review navigator follow-up
Smart Review revision 19e45ad passed all 11 workflows (CI 48842368098:
190 Python tests per platform, 13 browser tests, Windows packaging smoke).
Optional one-at-a-time mode preserves the default list and existing manual
review gates. Previous/next traverse the currently filtered proposals;
filter changes reset the cursor; analysis IDs scope the selected proposal.
When the selected item disappears after review, use its prior index clamped
to remaining proposals. Navigation seeks explicitly; the context control
seeks up to 250 ms before the proposal but not before the nonnegative
analysis start when that precedes the proposal. It does not start playback,
change the range, or apply edits. The user uses the existing transport.
Added a real-analysis smoke assertion and a separate read-only mocked
multi-proposal browser scenario for deterministic navigation, filtering,
empty boundaries and project nonmutation. Mock is UI evidence only, not
accuracy evidence. No backend or dependency changes. Hosted CI only.

## Review navigator CI follow-up
CI 48844429862: 190 Python tests passed on both platforms; 13/14 browser
checks passed, including the deterministic multi-proposal fixture. The
real-analysis pitch test incorrectly assumed its pitch proposal was first
in the mixed actionable category. Select the pitch filter before focusing;
retain all acceptance, undo, lock and context-seek assertions. No application
code change in this fix. Windows packaging job was cancelled after Linux
failure. Final CI must be observed on the new revision before handoff.
