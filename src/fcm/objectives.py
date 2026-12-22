"""Objectives of the collective decision.

    J = (1 - alpha - beta) * inefficiency + alpha * unfairness + beta * discomfort

* inefficiency: mean squared error between the aggregate of chosen plans and
  the operator's target, divided by a reference value (the selfish outcome),
  so 1.0 means "as bad as everyone acting alone".
* unfairness: standard deviation of the personal discomfort of the chosen
  plans - how unequally the burden of coordination is shared.
* discomfort: mean personal discomfort of the chosen plans.

This weighted form follows the efficiency / fairness / comfort trade-off
studied in EPOS-family collective learning (see README for references).

Unfairness can be computed from two running sums (sum of costs and sum of
squared costs), which is what lets the decentralized algorithm evaluate it
from aggregates only, without anyone seeing individual costs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Weights:
    alpha: float = 0.2  # fairness
    beta: float = 0.1   # personal comfort

    def __post_init__(self):
        if self.alpha < 0 or self.beta < 0 or self.alpha + self.beta > 1:
            raise ValueError("need alpha, beta >= 0 and alpha + beta <= 1")


def inefficiency(aggregate: np.ndarray, target: np.ndarray, ref: float = 1.0) -> float:
    return float(np.mean((aggregate - target) ** 2) / ref)


def std_from_sums(n: int, s1: float, s2: float) -> float:
    """Population standard deviation from count, sum and sum of squares."""
    if n <= 0:
        return 0.0
    var = s2 / n - (s1 / n) ** 2
    return float(np.sqrt(max(var, 0.0)))


def total_cost(ineff: float, unfair: float, disc: float, w: Weights) -> float:
    return (1 - w.alpha - w.beta) * ineff + w.alpha * unfair + w.beta * disc


@dataclass
class Outcome:
    choice: np.ndarray       # (N,) chosen plan index per agent
    inefficiency: float
    unfairness: float
    discomfort: float
    cost: float
    group_gap: float         # mean discomfort, peripheral minus central


def evaluate(scn, choice: np.ndarray, w: Weights, ref: float) -> Outcome:
    idx = np.arange(scn.n_agents)
    agg = scn.plans[idx, choice].sum(axis=0)
    c = scn.discomfort[idx, choice]
    ie = inefficiency(agg, scn.target, ref)
    uf = float(c.std())
    dc = float(c.mean())
    g = scn.group
    gap = float(c[g == 1].mean() - c[g == 0].mean()) if (g == 1).any() and (g == 0).any() else 0.0
    return Outcome(choice.copy(), ie, uf, dc, total_cost(ie, uf, dc, w), gap)


def selfish_reference(scn) -> float:
    """Inefficiency (un-normalized) when every agent takes its most comfortable plan."""
    idx = np.arange(scn.n_agents)
    choice = scn.discomfort.argmin(axis=1)
    agg = scn.plans[idx, choice].sum(axis=0)
    return inefficiency(agg, scn.target, 1.0)
