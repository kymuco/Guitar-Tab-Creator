# R6 — bounded full-phrase sequence alignment (development protocol)

R5 failed: 38/39 wrong original proposals had >50 ms onset mismatch.
This is a diagnostic proxy, not proof of causality. Test ordinal regularization
and full-phrase boundary constraints before adding more confidence filters.

## Frozen experiment
- Reuse R4/R5 crops, generated rapid clips, drafts, corruption rates and seeds.
  These are development data, not held-out. All excerpts have a known complete
  draft covering the clip. No reference timestamps, correct pitches, or note
  count beyond the draft enter alignment. No real rhythm information supplied.
- Compare original semi-global order alignment, full global alignment with
  original match/gap/merge costs, and global plus rank penalty, crossed with
  original and short YIN. Full global charges leading/trailing insertion 1.7
  rather than discounting leading and freely ignoring trailing observations.
  Rank penalty 0.45 * min(2, |(i-0.5)/n - (j-0.5)/m| * min(n,m)).
  Merge uses midpoint of two observation ranks. Same original match_cost,
  allowed, deletion=2.2, insertion=1.7 and merge=0.4.
- Research function rejects non-order, anchored or manually timed inputs and
  time locks. Only use when complete phrase coverage is externally established;
  do not replace production semi-global alignment for partial drafts.
- Inject research alignment only in benchmark using scoped unittest.mock.patch.
  Actual compare_draft proposal generation and existing locks/confidence gates
  unchanged. Report all six modes, same note-level safety/repair metrics as R5,
  matched events and onset-correct matches against reference only in scoring.
- Primary candidate rank+baseline versus original baseline: on real clips,
  total remaining errors across 25/50% levels strictly lower; no extra clean
  harm or strong false proposals at any level; repair recall loss <=0.02 per
  corrupted level. At least 40 real notes across 2 tracks. Other modes
  exploratory; no tuning or promotion on these data.
- Include partial-phrase counterexample as a separate unit/diagnostic scope;
  full-phrase knowledge is a strong restriction. No changes to production,
  no new dependencies, CI only.
