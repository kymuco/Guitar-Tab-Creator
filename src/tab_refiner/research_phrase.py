"""Exact min-marginal mapping costs in the stage 6.10 order-alignment graph."""

from math import inf, isfinite

from .alignment import allowed, match_cost
from .audio import check_cancel


def mapping_costs(groups, observations, state, config, cancel):
    """Return per-group mapping -> cheapest complete path cost.

    No path authorizes an edit. Scope deliberately excludes anchored,
    rhythm and manually timed alignment. Free trailing audio is modeled
    by a zero-cost terminal from every cell in the last group row.
    """
    n, m = len(groups), len(observations)
    if n > 128 or m > 256:
        raise ValueError("research phrase exceeds bounds")
    if (
        config.alignment != "order" or state["anchors"] or state.get("timing")
        or any("time" in g["locked_fields"] for g in groups)
    ):
        raise ValueError("requires unanchored order-mode phrase")
    check_cancel(cancel)
    if any(
        not isfinite(o["midi"]) or not isfinite(o["periodicity"])
        or not 0 <= o["periodicity"] <= 1
        for o in observations
    ):
        raise ValueError("invalid observation cost inputs")
    if any(not isfinite(g["base_midi"]) for g in groups):
        raise ValueError("invalid group pitch")

    def edges(i, j):
        if i == n:
            return
        yield i + 1, j, 2.2, ()
        if j == m:
            return
        yield i, j + 1, 0.35 if i == 0 else 1.7, None
        group, observation = groups[i], observations[j]
        if allowed(group, observation, state, config):
            yield i + 1, j + 1, match_cost(group, observation, config), (j,)
        if j + 1 < m:
            following = observations[j + 1]
            if (
                abs(observation["midi"] - following["midi"]) < 0.5
                and following["onset_us"] - observation["offset_us"] < 120000
                and allowed(group, observation, state, config)
                and allowed(group, following, state, config, continuation=True)
            ):
                yield i + 1, j + 2, match_cost(group, following, config) + 0.4, (j, j + 1)

    forward = [[inf] * (m + 1) for _ in range(n + 1)]
    backward = [[inf] * (m + 1) for _ in range(n + 1)]
    forward[0][0] = 0.0
    backward[n] = [0.0] * (m + 1)
    for i in range(n):
        check_cancel(cancel)
        for j in range(m + 1):
            for k, l, cost, _ in edges(i, j):
                forward[k][l] = min(forward[k][l], forward[i][j] + cost)
    for i in range(n - 1, -1, -1):
        check_cancel(cancel)
        for j in range(m, -1, -1):
            backward[i][j] = min(cost + backward[k][l] for k, l, cost, _ in edges(i, j))
    result = [{} for _ in groups]
    for i in range(n):
        check_cancel(cancel)
        for j in range(m + 1):
            for k, l, cost, mapping in edges(i, j):
                if mapping is None:
                    continue
                total = forward[i][j] + cost + backward[k][l]
                if isfinite(total):
                    result[i][mapping] = min(result[i].get(mapping, inf), total)
    return result
