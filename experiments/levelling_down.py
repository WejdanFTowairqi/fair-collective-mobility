"""Does fairness come from lifting the worst-off, or from pulling others down?

Levelling down (Mittelstadt, Wachter & Russell, 2024) means reaching a more
equal outcome by making better-off people worse off without making anyone
better off. This script tracks *who* gains and loses as the fairness weight
alpha grows, using each rider's own discomfort (lower is better).

    python experiments/levelling_down.py            # 10 seeds
    python experiments/levelling_down.py --quick    # 2 seeds

Writes results/levelling_down.csv and prints a summary table.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fcm import Weights, centralized, collective, make_campus_scenario, selfish, selfish_reference  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
BETA = 0.1
FIELDS = ["central_mean", "peripheral_mean", "worst_off", "bottom10_mean",
          "share_worse_vs_a0", "share_better_vs_a0"]


def per_agent(scn, choice):
    return scn.discomfort[np.arange(scn.n_agents), choice]


def describe(scn, d, d0):
    worst10 = np.sort(d)[-max(1, len(d) // 10):]  # highest discomfort = worst-off
    return {
        "central_mean": float(d[scn.group == 0].mean()),
        "peripheral_mean": float(d[scn.group == 1].mean()),
        "worst_off": float(d.max()),
        "bottom10_mean": float(worst10.mean()),
        "share_worse_vs_a0": float(np.mean(d > d0 + 1e-9)),
        "share_better_vs_a0": float(np.mean(d < d0 - 1e-9)),
    }


def run(seeds, iterations):
    rows = []
    for seed in seeds:
        scn = make_campus_scenario(seed=seed)
        ref = selfish_reference(scn)
        d_self = per_agent(scn, selfish(scn, Weights(0.0, BETA), ref).choice)
        rows.append({"seed": seed, "alpha": 0.0, "method": "selfish",
                     **describe(scn, d_self, d_self)})
        base = {}
        for a in ALPHAS:
            w = Weights(alpha=a, beta=BETA)
            res = {"centralized": centralized(scn, w, ref, seed=seed),
                   "collective": collective(scn, w, ref, iterations=iterations)[0]}
            for method, o in res.items():
                d = per_agent(scn, o.choice)
                if a == 0.0:
                    base[method] = d
                rows.append({"seed": seed, "alpha": a, "method": method,
                             **describe(scn, d, base[method])})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    seeds = [0, 1] if args.quick else list(range(10))
    rows = run(seeds, iterations=40)

    summary = []
    for method in ("selfish", "centralized", "collective"):
        for a in (ALPHAS if method != "selfish" else [0.0]):
            sel = [r for r in rows if r["method"] == method and r["alpha"] == a]
            rec = {"method": method, "alpha": a}
            for f in FIELDS:
                v = np.array([r[f] for r in sel])
                rec[f + "_mean"], rec[f + "_sd"] = float(v.mean()), float(v.std())
            summary.append(rec)

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "levelling_down.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        wr.writeheader()
        wr.writerows(summary)

    print(f"seeds={len(seeds)}  (discomfort: lower is better)")
    print(f"{'method':<12}{'alpha':>6}{'central':>9}{'periph.':>9}{'worst':>8}"
          f"{'worst10%':>10}{'worse%':>8}{'better%':>9}")
    for r in summary:
        print(f"{r['method']:<12}{r['alpha']:>6.1f}{r['central_mean_mean']:>9.3f}"
              f"{r['peripheral_mean_mean']:>9.3f}{r['worst_off_mean']:>8.3f}"
              f"{r['bottom10_mean_mean']:>10.3f}{100 * r['share_worse_vs_a0_mean']:>7.0f}%"
              f"{100 * r['share_better_vs_a0_mean']:>8.0f}%")


if __name__ == "__main__":
    main()
