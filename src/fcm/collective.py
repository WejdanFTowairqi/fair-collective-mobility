"""Decentralized, fairness-aware collective decision-making on a tree.

A simplified algorithm *inspired by* I-EPOS (Pournaras et al., 2018); it is
not a faithful reimplementation. Agents are arranged in a balanced binary
tree. Each iteration has two phases:

* Bottom-up: each agent receives from its children only the *aggregate* of
  their subtree (a demand vector plus two scalars: the sum and the sum of
  squares of discomfort). The agent decides whether to *approve* each child's
  new subtree choices or ask that subtree to keep its previous ones, and picks
  its own plan, minimizing the weighted cost of
  (rest of the system, previous iteration) + (children's subtrees) + (own plan).
  It then passes its subtree aggregate up.
* Top-down: the root broadcasts the new global aggregate, so every agent
  knows the "rest of the system" for the next iteration.

Personal plans and costs never leave the agent - only sums travel. (A known
limitation: the parent of a leaf can infer that leaf's choice; see README.)

The approve/reject step prevents everyone from over-correcting the same
imbalance at once, which otherwise makes the system oscillate.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np

from .objectives import Outcome, Weights, evaluate, inefficiency, std_from_sums, total_cost


def tree_children(n: int) -> list[list[int]]:
    """Children of each node in a balanced binary tree laid out in heap order."""
    return [[c for c in (2 * i + 1, 2 * i + 2) if c < n] for i in range(n)]


def subtree_members(children: list[list[int]]) -> list[np.ndarray]:
    n = len(children)
    members: list[list[int]] = [[i] for i in range(n)]
    for i in reversed(range(n)):
        for c in children[i]:
            members[i].extend(members[c])
    return [np.array(m) for m in members]


@dataclass
class History:
    cost: list = field(default_factory=list)
    inefficiency: list = field(default_factory=list)
    unfairness: list = field(default_factory=list)
    discomfort: list = field(default_factory=list)
    messages: int = 0  # aggregate messages exchanged (up + down)


def collective(scn, w: Weights, ref: float, iterations: int = 40) -> tuple[Outcome, History]:
    N, K, D = scn.n_agents, scn.n_plans, scn.target.size
    children = tree_children(N)
    members = subtree_members(children)
    size = np.array([len(m) for m in members])
    hist = History()

    choice = np.zeros(N, dtype=int)
    # Previous-iteration state, known to each agent after the top-down phase.
    g_agg, g_s1, g_s2 = np.zeros(D), 0.0, 0.0
    p_agg = np.zeros((N, D))   # each subtree's aggregate last iteration
    p_s1 = np.zeros(N)
    p_s2 = np.zeros(N)

    for it in range(iterations):
        new_choice = choice.copy()
        n_agg = np.zeros((N, D))
        n_s1 = np.zeros(N)
        n_s2 = np.zeros(N)

        for i in reversed(range(N)):  # bottom-up, leaves first
            if it == 0:
                rest_agg, rest_s1, rest_s2, rest_n = np.zeros(D), 0.0, 0.0, 0
                tgt = scn.target * (size[i] / N)  # only its subtree is visible
            else:
                rest_agg = g_agg - p_agg[i]
                rest_s1, rest_s2 = g_s1 - p_s1[i], g_s2 - p_s2[i]
                rest_n = N - size[i]
                tgt = scn.target
            n_view = rest_n + size[i]

            # Options per child: approve its new subtree, or keep the old one
            # (no "old" exists in the first iteration).
            ch = children[i]
            opts = [(True,)] if it == 0 else [(True, False)]
            best = None
            for combo in product(*(opts[0] for _ in ch)):
                a = np.zeros(D)
                s1 = s2 = 0.0
                for c, approve in zip(ch, combo):
                    if approve:
                        a = a + n_agg[c]; s1 += n_s1[c]; s2 += n_s2[c]
                    else:
                        a = a + p_agg[c]; s1 += p_s1[c]; s2 += p_s2[c]
                for k in range(K):
                    ck = scn.discomfort[i, k]
                    t1, t2 = rest_s1 + s1 + ck, rest_s2 + s2 + ck * ck
                    ie = inefficiency(rest_agg + a + scn.plans[i, k], tgt, ref)
                    j = total_cost(ie, std_from_sums(n_view, t1, t2), t1 / n_view, w)
                    if best is None or j < best[0] - 1e-12:
                        best = (j, combo, k, a, s1, s2)
            _, combo, k, a, s1, s2 = best
            for c, approve in zip(ch, combo):
                if not approve:  # the whole subtree keeps its previous plans
                    m = members[c]
                    new_choice[m] = choice[m]
                    n_agg[m], n_s1[m], n_s2[m] = p_agg[m], p_s1[m], p_s2[m]
            new_choice[i] = k
            ck = scn.discomfort[i, k]
            n_agg[i] = a + scn.plans[i, k]
            n_s1[i], n_s2[i] = s1 + ck, s2 + ck * ck
            hist.messages += 1  # one aggregate (and approvals) per tree edge/root

        hist.messages += N - 1  # top-down broadcast of the global aggregate
        choice = new_choice
        g_agg, g_s1, g_s2 = n_agg[0], n_s1[0], n_s2[0]
        p_agg, p_s1, p_s2 = n_agg, n_s1, n_s2

        cur = evaluate(scn, choice, w, ref)
        hist.cost.append(cur.cost)
        hist.inefficiency.append(cur.inefficiency)
        hist.unfairness.append(cur.unfairness)
        hist.discomfort.append(cur.discomfort)

    return evaluate(scn, choice, w, ref), hist
