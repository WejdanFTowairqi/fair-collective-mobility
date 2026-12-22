"""Reproduce the results and figures in the README.

    python experiments/run_experiments.py            # full run (10 seeds)
    python experiments/run_experiments.py --quick    # 2 seeds, for a smoke test

Writes results/tradeoff.csv, results/convergence.csv and two PNG figures.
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
METRICS = ["inefficiency", "unfairness", "discomfort", "group_gap", "cost"]

# Chart colours (categorical slots 1-2 of a validated palette) and text inks.
BLUE, ORANGE, GREY, INK, QUIET = "#257de0", "#f47230", "#8a8a8a", "#191919", "#666666"


def run(seeds: list[int], iterations: int):
    rows, conv = [], {}
    for seed in seeds:
        scn = make_campus_scenario(seed=seed)
        ref = selfish_reference(scn)
        for a in ALPHAS:
            w = Weights(alpha=a, beta=BETA)
            res = {
                "selfish": selfish(scn, w, ref),
                "centralized": centralized(scn, w, ref, seed=seed),
            }
            res["collective"], hist = collective(scn, w, ref, iterations=iterations)
            for method, o in res.items():
                rows.append({"seed": seed, "alpha": a, "beta": BETA, "method": method,
                             **{m: getattr(o, m) for m in METRICS}})
            if a == 0.4:
                conv[seed] = (hist, res["centralized"].cost, res["selfish"].cost, hist.messages)
    return rows, conv


def summarize(rows):
    out = []
    for method in ("selfish", "centralized", "collective"):
        for a in ALPHAS:
            sel = [r for r in rows if r["method"] == method and r["alpha"] == a]
            rec = {"method": method, "alpha": a}
            for m in METRICS:
                v = np.array([r[m] for r in sel])
                rec[m + "_mean"], rec[m + "_sd"] = float(v.mean()), float(v.std())
            out.append(rec)
    return out


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(rows)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c8c8c8")
    ax.tick_params(colors=QUIET, labelsize=9)
    ax.grid(axis="y", color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)


def plot(summary, conv):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    get = lambda method, m: (np.array([r[m + "_mean"] for r in summary if r["method"] == method]),
                             np.array([r[m + "_sd"] for r in summary if r["method"] == method]))

    # Figure 1: fairness trade-off.
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    panels = [("inefficiency", "Supply-demand mismatch\n(1.0 = everyone acts alone)"),
              ("unfairness", "Unfairness\n(SD of personal discomfort)"),
              ("group_gap", "Peripheral minus central\nmean discomfort")]
    for ax, (m, title) in zip(axes, panels):
        style(ax)
        for method, color, ls in (("collective", BLUE, "-"), ("centralized", ORANGE, "-"), ("selfish", GREY, "--")):
            mu, sd = get(method, m)
            ax.plot(ALPHAS, mu, color=color, lw=2, ls=ls, marker="o" if ls == "-" else None, ms=4)
            if ls == "-":
                ax.fill_between(ALPHAS, mu - sd, mu + sd, color=color, alpha=0.12, lw=0)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("fairness weight  \u03b1", fontsize=9, color=QUIET)
    axes[0].set_ylim(bottom=0)
    # Direct labels on the first panel.
    mu_c, _ = get("collective", "inefficiency")
    axes[0].annotate("decentralized (this repo)", (ALPHAS[-1], mu_c[-1]), xytext=(-4, 10),
                     textcoords="offset points", ha="right", fontsize=8.5, color=INK)
    axes[0].annotate("selfish", (ALPHAS[-1], 1.0), xytext=(-4, -12), textcoords="offset points",
                     ha="right", fontsize=8.5, color=INK)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=BLUE, lw=2, marker="o", ms=4, label="Decentralized (aggregates only)"),
               Line2D([], [], color=ORANGE, lw=2, marker="o", ms=4, label="Centralized (sees all data)"),
               Line2D([], [], color=GREY, lw=2, ls="--", label="Selfish (no coordination)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.02), labelcolor=INK)
    fig.suptitle("Raising the fairness weight shrinks the burden gap at little cost to efficiency",
                 x=0.01, ha="left", fontsize=12, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(os.path.join(OUT, "fig_tradeoff.png"), dpi=200, facecolor="white")
    plt.close(fig)

    # Figure 2: convergence at alpha = 0.4.
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    style(ax)
    curves = np.array([h.cost for h, *_ in conv.values()])
    it = np.arange(1, curves.shape[1] + 1)
    ax.plot(it, curves.mean(axis=0), color=BLUE, lw=2)
    ax.fill_between(it, curves.min(axis=0), curves.max(axis=0), color=BLUE, alpha=0.12, lw=0)
    cent = np.mean([c for _, c, _, _ in conv.values()])
    ax.axhline(cent, color=ORANGE, lw=2)
    ax.text(it[-1], cent, "centralized", ha="right", va="bottom", fontsize=8.5, color=INK)
    ax.text(it[-1], curves.mean(axis=0)[-1], "decentralized", ha="right", va="top", fontsize=8.5, color=INK)
    ax.set_xlabel("iteration", fontsize=9, color=QUIET)
    ax.set_ylabel("weighted cost J", fontsize=9, color=QUIET)
    ax.set_ylim(bottom=0)
    ax.set_title("Decentralized agents come within 2% of the centralized cost by iteration 15",
                 fontsize=11, color=INK, loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_convergence.png"), dpi=200, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--iterations", type=int, default=40)
    args = ap.parse_args()
    seeds = [0, 1] if args.quick else list(range(10))
    os.makedirs(OUT, exist_ok=True)

    rows, conv = run(seeds, args.iterations)
    summary = summarize(rows)
    write_csv(os.path.join(OUT, "tradeoff_raw.csv"), rows)
    write_csv(os.path.join(OUT, "tradeoff.csv"), summary)
    write_csv(os.path.join(OUT, "convergence.csv"),
              [{"seed": s, "iteration": i + 1, "cost": c}
               for s, (h, *_) in conv.items() for i, c in enumerate(h.cost)])
    plot(summary, conv)

    print(f"seeds={len(seeds)}  messages per run (N=200, 40 it.) = {next(iter(conv.values()))[3]}")
    print(f"{'method':12s} {'alpha':>5s} " + " ".join(f"{m:>13s}" for m in METRICS))
    for r in summary:
        print(f"{r['method']:12s} {r['alpha']:5.1f} " +
              " ".join(f"{r[m + '_mean']:6.3f}\u00b1{r[m + '_sd']:5.3f}" for m in METRICS))


if __name__ == "__main__":
    main()
