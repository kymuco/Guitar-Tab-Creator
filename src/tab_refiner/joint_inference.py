"""Research-only exact k-best inference on the existing fusion candidate chain.

The objective is unchanged: unary candidate costs plus adjacent transition costs.
No score mutation, confidence promotion or new evidence is performed.
"""

import math
from heapq import nsmallest

from .audio import check_cancel
from .fusion import transition

ALGORITHM = "exact-chain-kbest-r0"


def exact_paths(segments, cancel, keep=3):
    """Return k lowest-cost distinct paths, with the existing fusion result shape.

    Retaining k prefixes *per ending state* is exact for a first-order chain.
    Costs are heuristic, not probabilities. Tie order is deterministic but can
    differ from the global beam. Complexity O(T * C^2 * k log(k)), memory O(T*C*k).
    """
    if type(keep) is not int or not 1 <= keep <= 24:
        raise ValueError("keep must be an integer in [1, 24]")
    check_cancel(cancel)
    if not segments:
        return [{"cost": 0.0, "steps": []}]
    layers = [[(0.0, None)]]
    previous = [None]
    for index, segment in enumerate(segments):
        check_cancel(cancel)
        candidates = segment["candidates"]
        if not 1 <= len(candidates) <= 24:
            raise ValueError("expected 1 to 24 candidates")
        elapsed = segment["onset_us"] - segments[index - 1]["onset_us"] if index else 1
        if elapsed < 0:
            raise ValueError("onsets must be nondecreasing")
        current = []
        for ci, candidate in enumerate(candidates):
            check_cancel(cancel)
            unary = candidate["cost"]
            if not math.isfinite(unary):
                raise ValueError("nonfinite candidate cost")
            options = []
            for prior, prefixes in zip(previous, layers):
                travel = transition(prior, candidate, elapsed)
                for cost, node in prefixes:
                    total = cost + unary + travel
                    if not math.isfinite(total):
                        raise ValueError("nonfinite path cost")
                    options.append((total, (ci, travel, node)))
            current.append(nsmallest(keep, options, key=lambda item: item[0]))
        layers, previous = current, candidates
    paths = []
    for cost, node in nsmallest(keep, (p for layer in layers for p in layer), key=lambda item: item[0]):
        steps = []
        while node is not None:
            ci, travel, node = node
            steps.append({"candidate_index": ci, "transition_cost": travel})
        paths.append({"cost": cost, "steps": list(reversed(steps))})
    return paths
