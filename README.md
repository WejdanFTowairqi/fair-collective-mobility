# fair-collective-mobility

**Decentralized, fairness-aware collective decision-making for shared campus mobility.**

A small research prototype that asks one question:

> Can many self-interested agents coordinate a shared resource *without* a central
> planner seeing their personal data — and can we control *who* pays the price of
> coordination?

The application is a campus bike / e-scooter fleet: riders choose where and when to
pick up a vehicle, and the operator wants demand to match the fleet. The method is
general: the same structure appears wherever many people's individual choices add up
to a shared outcome (energy use, data sharing, staff or resource allocation).

![Fairness trade-off](results/fig_tradeoff.png)

## Key results (synthetic campus, 200 riders, 10 random seeds)

| Method | Fairness weight α | Supply–demand mismatch (1.0 = selfish) | Unfairness (SD of discomfort) | Mean discomfort | Peripheral − central gap |
|---|---|---|---|---|---|
| Selfish (no coordination) | – | 1.000 | 0.103 | 0.195 | 0.198 |
| Centralized (sees all data) | 0.0 | 0.088 | 0.126 | 0.250 | 0.212 |
| **Decentralized (this repo)** | 0.0 | **0.077** | 0.130 | 0.257 | 0.221 |
| Centralized (sees all data) | 0.4 | 0.066 | 0.098 | 0.280 | 0.156 |
| **Decentralized (this repo)** | 0.4 | **0.064** | **0.094** | 0.285 | **0.151** |
| Centralized (sees all data) | 0.7 | 0.068 | 0.069 | 0.292 | 0.104 |
| **Decentralized (this repo)** | 0.7 | **0.067** | **0.064** | 0.294 | **0.095** |

Means over 10 seeds; standard deviations are in `results/tradeoff.csv`.

1. **Coordination removes about 92–94% of the supply–demand mismatch** compared with
   everyone acting alone.
2. **The decentralized method matches the centralized optimizer** (within one standard
   deviation on every metric) while each agent shares only aggregate sums.
3. **Coordination has a price, and fairness decides who pays it.** Without a fairness
   term (α = 0) the burden falls unevenly: unfairness rises above the selfish level and
   peripheral residents carry more of it. Raising α from 0 to 0.7 cuts unfairness by
   51% and the peripheral–central gap by 57%, while mismatch stays flat and mean
   discomfort rises by 14%.
4. From α ≈ 0.3, the coordinated outcome is **fairer than no coordination at all**.

![Convergence](results/fig_convergence.png)

## The model

Each rider *i* privately generates *K* = 8 candidate **plans** (a pick-up station and
time slot near their preferred one). Each plan has a personal **discomfort**
*c<sub>ik</sub>* (walking distance from home, a detour if it is not the station they
need, and the cost of leaving earlier or later). The operator publishes a **target**
demand profile over 8 stations × 12 hourly slots.

The collective chooses one plan per rider to minimize

```
J = (1 − α − β) · inefficiency  +  α · unfairness  +  β · discomfort
```

* **inefficiency**: mean squared error between the sum of chosen plans and the target,
  normalized so the selfish outcome scores 1.0;
* **unfairness**: standard deviation of the chosen plans' discomfort;
* **discomfort**: mean discomfort of the chosen plans.

This efficiency / fairness / comfort trade-off follows the formulation studied in
EPOS-family collective learning [1–4]. Unfairness is computed from two running sums
(Σc and Σc²), so it can be evaluated from aggregates without revealing anyone's cost —
the same observation made in [4].

## The algorithm (simplified, I-EPOS-inspired)

Agents form a balanced binary tree. Each iteration:

1. **Bottom-up.** Each agent receives from its children only their subtree aggregate
   (a 96-value demand vector plus Σc and Σc²). It decides whether to **approve** each
   child's new choices or ask that subtree to keep its previous ones, then picks its own
   plan to minimize *J* for (rest of the system from the last iteration) + (approved
   subtrees) + (own plan), and passes its aggregate up.
2. **Top-down.** The root broadcasts the new global aggregate.

The approve/reject step stops every agent from over-correcting the same imbalance at
once. This is a teaching-scale simplification inspired by I-EPOS [1], **not** a
faithful reimplementation; the reference implementation is the EPOS project's own
open-source code.

Baselines: **selfish** (each rider takes their most comfortable plan) and
**centralized** coordinate descent by a planner that sees every plan and cost.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                         # 8 tests, < 1 s
python experiments/run_experiments.py       # ~1 min on a laptop; writes results/
python experiments/run_experiments.py --quick
```

```
src/fcm/scenario.py      synthetic campus, plans, discomfort, target
src/fcm/objectives.py    inefficiency, unfairness, weighted cost
src/fcm/collective.py    decentralized tree algorithm
src/fcm/baselines.py     selfish and centralized baselines
experiments/             reproduces every number and figure above
tests/                   unit and behaviour tests
```

## Limitations (honest list)

* **Synthetic data.** Station locations, demand peaks and discomfort weights are
  invented; results show behaviour, not real-world magnitudes.
* **Privacy is structural, not formal.** Only aggregates travel, but the parent of a
  leaf can infer that leaf's choice, and repeated aggregates may leak information. No
  differential-privacy guarantee is claimed.
* **Static, one-shot choices.** No rebalancing trucks, no stochastic arrivals, no
  agents who change their minds or misreport.
* **Fairness is one number.** SD of discomfort captures inequality of burden, not
  group-specific or procedural fairness; the peripheral–central gap is reported as a
  first group-level check.

## Next steps

1. Replace synthetic demand with campus living-lab data (gate counts, timetable,
   shuttle and parking records).
2. Use language-model agents to turn riders' free-text constraints into candidate plans
   ("I must reach building 8 by 9:00") and study whether that helps or harms fairness.
3. Quantify information leakage of the aggregates and test differentially private
   variants.
4. Apply the same machinery to an institutional allocation problem (e.g., staff or
   resource allocation in a university) where decisions affect people directly and
   must be explainable.

## References

1. E. Pournaras, P. Pilgerstorfer, T. Asikis. *Decentralized Collective Learning for
   Self-managed Sharing Economies.* ACM Transactions on Autonomous and Adaptive Systems
   13(2), 2018. doi:10.1145/3277668
2. E. Pournaras. *Collective Learning: A 10-Year Odyssey to Human-centered Distributed
   Intelligence.* IEEE ACSOS, 2020.
3. E. Pournaras, M. C. Ballandies, S. Bennati, C. Chen. *Collective privacy recovery:
   Data-sharing coordination via decentralized artificial intelligence.* PNAS Nexus
   3(2), pgae029, 2024. doi:10.1093/pnasnexus/pgae029
4. J. Nikolić, M. K. Zuziak, E. Pournaras. *The Optimization Trilemma: Efficiency,
   Comfort and Fairness in Decentralized Multi-agent Coordination.* arXiv:2607.17311, 2026.

## About

Built by **Wejdan Al-Towairqi** (Princess Nourah bint Abdulrahman University) as a
starting point for PhD research on trustworthy collective decision-making in
multi-agent systems. Developed with AI-assisted coding; the design, experiments and
interpretation are the author's responsibility. MIT licence.
