"""Baselines: selfish choice and a centralized coordinate-descent baseline with full information."""
from __future__ import annotations

import numpy as np

from .objectives import Outcome, Weights, evaluate, inefficiency, std_from_sums, total_cost


def selfish(scn, w: Weights, ref: float) -> Outcome:
    """Every agent picks its own most comfortable plan, ignoring others."""
    return evaluate(scn, scn.discomfort.argmin(axis=1), w, ref)


def centralized(scn, w: Weights, ref: float, max_rounds: int = 50, seed: int = 0) -> Outcome:
    """Coordinate descent by a central planner that sees every plan and cost.

    Not privacy-preserving: it needs all personal data in one place. Used as
    a strong reference point for the decentralized method.
    """
    rng = np.random.default_rng(seed)
    N = scn.n_agents
    idx = np.arange(N)
    choice = scn.discomfort.argmin(axis=1)
    agg = scn.plans[idx, choice].sum(axis=0)
    costs = scn.discomfort[idx, choice].copy()
    s1, s2 = costs.sum(), (costs ** 2).sum()

    for _ in range(max_rounds):
        changed = 0
        for i in rng.permutation(N):
            base = agg - scn.plans[i, choice[i]]
            b1, b2 = s1 - costs[i], s2 - costs[i] ** 2
            best_k, best_j = choice[i], np.inf
            for k in range(scn.n_plans):
                c = scn.discomfort[i, k]
                ie = inefficiency(base + scn.plans[i, k], scn.target, ref)
                uf = std_from_sums(N, b1 + c, b2 + c * c)
                j = total_cost(ie, uf, (b1 + c) / N, w)
                if j < best_j - 1e-12:
                    best_k, best_j = k, j
            if best_k != choice[i]:
                changed += 1
                choice[i] = best_k
                c = scn.discomfort[i, best_k]
                agg = base + scn.plans[i, best_k]
                s1, s2 = b1 + c, b2 + c * c
                costs[i] = c
        if changed == 0:
            break
    return evaluate(scn, choice, w, ref)
