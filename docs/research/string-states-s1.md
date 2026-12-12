# S1 — exact string-state feasibility across time

Research-only prerequisite for a polyphonic draft. Base D3b 5e15f952,
not dependent on the unvalidated D4a recognition result. D4a technical
CI 48990404378: 193 Python each OS, 11 UI; seven tests RED/GREEN,
real-track result not yet observed when protocol written.

Represent each fixed-pitch event by unique ID, integer MIDI and half-open
onset/offset interval. Explicit tuning high-to-low, physical fret limit,
capo; fret values relative to capo. Enumerate each event's possible
strings. At each onset/offset boundary enumerate injective assignments
of active notes to strings. A continued note must keep its string
across boundaries. Compute forward and backward reachability through
adjacent layers using shared-note signatures, retaining only states
on a complete feasible path. Report all globally supported string/fret
options per event, never claim a unique physical option was actually
played. No heuristic pruning, no arbitrary hand-span restriction.
A string may be reused at the exact end of a previous event. Unisons
can have different strings. Pitches and intervals remain unchanged.

Infeasible input retains individual options but no global supports.
Distinguish unplayable pitch, too many concurrent events, local string
conflict, and cross-boundary continuity conflict. No automatic note
deletion, transposition, duration shortening or edit. Empty is explicit.
Bound 256 events, 120s, 4–6 strings, 1–36 frets, <=512 boundaries,
<=720 assignments per slice; signature joins avoid quadratic transitions.
No runtime deps, external I/O, API, GP or UI change. A feasible assignment
does not guarantee human-playable hand positions, articulation or real
string identity. Static pitch with no string changes is the model;
slides, bends, pitch changes and noisy estimated duration need separate
handling. Not a whole-song engine yet. UI principle: show concrete
conflicting note intervals and alternatives, not a fabricated confidence.

Tests include future constraint, globally impossible but locally possible
slices, unison/release, capo, invalid inputs and independent exhaustive
oracle over 80 deterministic small cases. Full hosted CI, manual bounded
review, no independent security audit. No inference accuracy experiment
in S1; it establishes exactness of the physical model only.

Test-only baseline d9f32594f58138358a773642845e492c3480d2fd. Implementation uses signature joins both directions, retains per-event options, does not emit a selected fingering. No application or DSP files modified. The report distinguishes pitch and interval model feasibility, not actual execution. CI status not assumed.

## Fixture correction
CI 48991209563: 195 passed, 1 failed. The intended impossible case used MIDI 60, which is playable on string 3 fret 5 and hence actually feasible. Replace with MIDI 62 (only string 2 at this fret bound). The solver and independent exhaustive oracle are unchanged. Corrected fixture: A must be on string 2 during B, but must be on string 1 during C, while A sustains. This is a test error, not an observed solver defect. New CI required.
