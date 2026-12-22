import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fcm import Weights, centralized, collective, evaluate, make_campus_scenario, selfish, selfish_reference  # noqa: E402
from fcm.collective import subtree_members, tree_children  # noqa: E402
from fcm.objectives import std_from_sums  # noqa: E402


@pytest.fixture(scope="module")
def scn():
    return make_campus_scenario(n_agents=60, seed=3)


def test_scenario_shapes(scn):
    N, K, D = scn.plans.shape
    assert (N, K) == scn.discomfort.shape
    assert D == scn.target.size
    assert np.allclose(scn.plans.sum(axis=2), 1.0)  # every plan is one pick-up
    assert np.isclose(scn.target.sum(), N)          # target sized to the population


def test_std_from_sums_matches_numpy():
    x = np.random.default_rng(0).random(50)
    assert np.isclose(std_from_sums(50, x.sum(), (x ** 2).sum()), x.std())


def test_weights_validation():
    with pytest.raises(ValueError):
        Weights(alpha=0.8, beta=0.3)


def test_tree_covers_everyone():
    ch = tree_children(13)
    members = subtree_members(ch)
    assert sorted(members[0].tolist()) == list(range(13))
    assert sum(len(c) for c in ch) == 12  # N - 1 edges


def test_selfish_normalizes_to_one(scn):
    ref = selfish_reference(scn)
    assert np.isclose(selfish(scn, Weights(), ref).inefficiency, 1.0)


def test_collective_beats_selfish_and_is_close_to_centralized(scn):
    w = Weights(alpha=0.3, beta=0.1)
    ref = selfish_reference(scn)
    s = selfish(scn, w, ref)
    c = centralized(scn, w, ref)
    d, hist = collective(scn, w, ref, iterations=30)
    assert d.cost < s.cost
    assert d.cost <= c.cost * 1.15
    assert len(hist.cost) == 30


def test_fairness_weight_reduces_unfairness(scn):
    ref = selfish_reference(scn)
    lo, _ = collective(scn, Weights(alpha=0.0, beta=0.1), ref, iterations=30)
    hi, _ = collective(scn, Weights(alpha=0.7, beta=0.1), ref, iterations=30)
    assert hi.unfairness < lo.unfairness


def test_evaluate_is_consistent(scn):
    ref = selfish_reference(scn)
    o = evaluate(scn, np.zeros(scn.n_agents, dtype=int), Weights(), ref)
    assert o.cost >= 0 and o.inefficiency >= 0
