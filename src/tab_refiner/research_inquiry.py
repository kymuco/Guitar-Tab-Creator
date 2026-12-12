"""Research-only selection of the next timing question."""

from collections import Counter
from numbers import Integral


def _unique_onsets(event_ids, matches):
    known = set(event_ids)
    event_counts = Counter()
    observation_counts = Counter()
    rows = []
    for row in matches:
        event = row["event_id"]
        onset = row["onset_us"]
        observations = row["observation_ids"]
        if event not in known or isinstance(onset, bool) or not isinstance(onset, Integral) or onset < 0:
            raise ValueError("invalid match identity or time")
        if not isinstance(observations, list) or not all(isinstance(x, str) and x for x in observations):
            raise ValueError("invalid observation identities")
        event_counts[event] += 1
        observation_counts.update(observations)
        rows.append((event, int(onset), observations))
    return {
        event: onset for event, onset, observations in rows
        if event_counts[event] == 1 and len(observations) == 1 and observation_counts[observations[0]] == 1
    }


def choose_question(event_ids, anchored, baseline_matches, short_matches):
    """Return an unqueried interior index, or None when exhausted.

    Evidence is disagreement, not a probability of an error. Neither
    reference labels nor simulated answers are accepted by this interface.
    """
    if not 2 <= len(event_ids) <= 1200 or not all(isinstance(x, str) and x for x in event_ids):
        raise ValueError("invalid draft identities")
    if len(set(event_ids)) != len(event_ids):
        raise ValueError("duplicate draft identities")
    if any(type(i) is not int or not 0 <= i < len(event_ids) for i in anchored):
        raise ValueError("invalid anchor indices")
    if not {0, len(event_ids) - 1}.issubset(anchored):
        raise ValueError("endpoint anchors required")
    a = _unique_onsets(event_ids, baseline_matches)
    b = _unique_onsets(event_ids, short_matches)

    def priority(i):
        event = event_ids[i]
        one_missing = (event in a) != (event in b)
        difference = min(1000000, abs(a[event] - b[event])) if event in a and event in b else 0
        distance = min(abs(i - j) for j in anchored)
        return one_missing, difference, distance, -i

    return max((i for i in range(1, len(event_ids) - 1) if i not in anchored), key=priority, default=None)
