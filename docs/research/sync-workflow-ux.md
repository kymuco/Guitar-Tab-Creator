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
