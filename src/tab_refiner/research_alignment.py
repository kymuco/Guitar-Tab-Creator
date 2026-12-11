"""R6: research-only global alignment for a known complete, unanchored phrase."""

from math import isfinite

import numpy as np

from .alignment import allowed, match_cost
from .audio import check_cancel


def align_full_phrase(groups, observations, state, config, cancel, *, rank_weight=0.0):
    """Global edit path with optional bounded ordinal prior; no true timestamps.

    Caller must establish complete phrase coverage. Not a replacement for
    semi-global alignment on partial drafts. Existing proposal gates are
    deliberately outside this function.
    """
    n, m = len(groups), len(observations)
    if n > 1200 or m > 2400:
        raise ValueError("too many events")
    if (
        config.alignment != "order" or state["anchors"] or state.get("timing")
        or any("time" in g["locked_fields"] for g in groups)
    ):
        raise ValueError("requires complete unanchored order phrase without timing overrides")
    if not isfinite(rank_weight) or not 0 <= rank_weight <= 1:
        raise ValueError("invalid rank weight")
    check_cancel(cancel)
    costs = np.full((n + 1, m + 1), np.inf)
    back = np.zeros((n + 1, m + 1), dtype=np.int8)
    costs[:, 0], costs[0, :] = np.arange(n + 1) * 2.2, np.arange(m + 1) * 1.7
    back[1:, 0], back[0, 1:] = 2, 3

    def prior(i, observation_center):
        return rank_weight * min(2, abs((i - 0.5) / n - observation_center / m) * min(n, m))

    for i, group in enumerate(groups, 1):
        check_cancel(cancel)
        for j, observation in enumerate(observations, 1):
            choices = [
                costs[i - 1, j - 1] + match_cost(group, observation, config) + prior(i, j - 0.5)
                if allowed(group, observation, state, config) else np.inf,
                costs[i - 1, j] + 2.2,
                costs[i, j - 1] + 1.7,
            ]
            if (
                j >= 2
                and abs(observations[j - 2]["midi"] - observation["midi"]) < 0.5
                and observation["onset_us"] - observations[j - 2]["offset_us"] < 120000
                and allowed(group, observations[j - 2], state, config)
                and allowed(group, observation, state, config, continuation=True)
            ):
                choices.append(costs[i - 1, j - 2] + match_cost(group, observation, config)
                               + 0.4 + prior(i, j - 1))
            k = int(np.argmin(choices))
            costs[i, j], back[i, j] = choices[k], k + 1
    path = []
    i, j = n, m
    while i or j:
        operation = int(back[i, j])
        if operation == 1:
            path.append((i - 1, [j - 1]))
            i, j = i - 1, j - 1
        elif operation == 2:
            path.append((i - 1, []))
            i -= 1
        elif operation == 3:
            path.append((None, [j - 1]))
            j -= 1
        elif operation == 4:
            path.append((i - 1, [j - 2, j - 1]))
            i, j = i - 1, j - 2
        else:
            raise ValueError("invalid backpointer")
    return list(reversed(path)), float(costs[n, m])
