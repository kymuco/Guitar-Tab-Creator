# D4b — joint spectral hypothesis prototype

D4a actual run 48990404392: 62 additions, 11 incremental matches,
F1 .714801 -> .708210; gate false. Do not enable. D4b is a different
research hypothesis, no forced primary and no reference pitch labels.
For one measured frame, enumerate up to 12 playable fundamental
candidates whose first and second harmonics have independent peak
support (35 cents, second amplitude >= .25 of fundamental).
Rank at most three pitches jointly by total unique explained peak
amplitude fraction minus .15 per pitch. A measured peak contributes
only once even if explained by multiple pitches. First eight harmonics
are used for coverage. Enumerate all 1–3 candidate sets; require an
injective possible string assignment, respecting explicit tuning, capo
and physical fret bound. No hand-span cost; no asserted string identity.
Only return positive-scoring top five hypotheses; deterministic ties:
fewer pitches, lexicographic pitches. Return selected_pitches null;
ranking is not probability or a confirmed note. Empty evidence abstains.
Input <=64 peaks, finite frequencies from 1 to 12000 Hz, nonnegative
finite amplitudes <=1e12, bounded instrument; top 12 by measured
fundamental strength then MIDI. Normalize using total measured peak
amplitude. Duplicate frequencies are allowed as separate input peaks;
actual spectral extractor should supply unique local maxima.
This is a bounded frame scorer, NOT yet a temporal decoder, GP generator,
six-string joint state or benchmarked transcription improvement. Next
connect to S1 interval consistency and real full-track benchmark before
any promotion. Synthetic tests demonstrate only model contract.
No new dependencies, no external I/O, no production changes.
UI direction: expose competing musical hypotheses only where review helps,
not raw spectral scoring. Manual differential review; no independent audit.

Test-only baseline e341e2da424c09d58236a3f9ba00b76277cefb5f. The module compares all bounded candidate subsets, rejects local string collisions, and retains only ranked alternatives. No D4a or S1 implementation change. A temporal decoder and real-recording evaluation remain separate milestones.
