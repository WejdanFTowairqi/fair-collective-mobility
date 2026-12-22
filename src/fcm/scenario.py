"""Synthetic campus shared-mobility scenario.

A campus has S bike/e-scooter stations and T time slots. Each rider (agent)
privately generates K candidate *plans*: a pick-up (station, time slot) pair
near their preferred one. Every plan has a personal *discomfort* cost
(walking distance + time shift). The operator publishes a *target* demand
profile (bikes available per station and slot). The collective goal is that
the aggregate of everyone's chosen plans matches this target.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Scenario:
    plans: np.ndarray        # (N, K, S*T) one-hot pick-up vectors
    discomfort: np.ndarray   # (N, K) personal cost of each plan, in [0, 1]
    target: np.ndarray       # (S*T,) operator's target demand profile
    group: np.ndarray        # (N,) residence zone: 0 = central, 1 = peripheral
    stations: np.ndarray     # (S, 2) station coordinates (km)
    n_slots: int

    @property
    def n_agents(self) -> int:
        return self.plans.shape[0]

    @property
    def n_plans(self) -> int:
        return self.plans.shape[1]


def make_campus_scenario(
    n_agents: int = 200,
    n_stations: int = 8,
    n_slots: int = 12,
    n_plans: int = 8,
    peripheral_share: float = 0.3,
    time_weight: float = 0.15,
    seed: int = 0,
) -> Scenario:
    """Build a reproducible synthetic campus scenario.

    Demand is deliberately unbalanced: most riders prefer the two stations
    nearest the lecture halls and the morning peak, while the target (fleet
    supply) is spread more evenly. Peripheral riders live far from most
    stations, so their alternatives cost them more - this is what makes
    fairness non-trivial.
    """
    rng = np.random.default_rng(seed)
    S, T, K, N = n_stations, n_slots, n_plans, n_agents

    stations = rng.uniform(0.0, 2.0, size=(S, 2))
    # Popularity: stations 0 and 1 are the "lecture-hall" hotspots.
    pop = np.ones(S)
    pop[:2] = 4.0
    pop /= pop.sum()
    # Time-of-day demand: morning peak (slot 1-2) and smaller afternoon peak.
    tod = np.exp(-0.5 * ((np.arange(T) - 1.5) / 1.2) ** 2) + 0.5 * np.exp(
        -0.5 * ((np.arange(T) - 8.0) / 1.5) ** 2
    ) + 0.05
    tod /= tod.sum()

    group = (rng.random(N) < peripheral_share).astype(int)
    home = np.where(
        group[:, None] == 1,
        rng.uniform(2.2, 3.0, size=(N, 2)),  # peripheral housing
        rng.uniform(0.0, 2.0, size=(N, 2)),  # central housing
    )
    pref_station = rng.choice(S, size=N, p=pop)
    pref_slot = rng.choice(T, size=N, p=tod)

    dist = np.linalg.norm(home[:, None, :] - stations[None, :, :], axis=2)  # (N, S)
    max_dist = dist.max()

    plans = np.zeros((N, K, S * T))
    disc = np.zeros((N, K))
    for i in range(N):
        # Candidate (station, shift) pairs ranked by personal discomfort.
        cands = []
        for s in range(S):
            for shift in (-2, -1, 0, 1, 2):
                t = pref_slot[i] + shift
                if not 0 <= t < T:
                    continue
                # Walking from home to the station, plus a detour penalty if it
                # is not the station next to where the rider needs to go, plus
                # the cost of leaving earlier or later than planned.
                walk = dist[i, s] / max_dist
                detour = 0.0 if s == pref_station[i] else 0.1
                c = 0.6 * walk + detour + time_weight * abs(shift)
                cands.append((c, s, t))
        cands.sort()
        for k, (c, s, t) in enumerate(cands[:K]):
            plans[i, k, s * T + t] = 1.0
            disc[i, k] = c
    disc = np.clip(disc, 0.0, 1.0)

    # Target: fleet supply spread over stations, following a flatter time profile.
    supply_station = np.full(S, 1.0 / S)
    supply_time = 0.5 * tod + 0.5 / T
    target = N * np.outer(supply_station, supply_time).ravel()

    return Scenario(plans, disc, target, group, stations, T)
