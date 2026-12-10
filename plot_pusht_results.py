"""Regenerate uncertainty-aware PushT summary figures from metrics.json."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def wilson(successes, n, z=1.96):
    if not n:
        return 0.0, 1.0
    p = successes / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, center - half), min(1.0, center + half)


def plot_results(outdir):
    out = Path(outdir)
    results = json.loads((out / "metrics.json").read_text())
    config = json.loads((out / "config.json").read_text())
    methods = [
        "Diffusion (single sample)",
        "Unguided (random candidate)",
        "Approx. terminal-state scorer",
        "Learned chunk critic",
    ]
    colors = ["#4C78A8", "#888888", "#59A14F", "#F2A541"]
    groups = {m: [r for r in results if r["method"] == m] for m in methods}

    fig, ax = plt.subplots(figsize=(9, 5.2))
    rates, lower, upper = [], [], []
    for method in methods:
        rows = groups[method]
        k, n = sum(r["success"] for r in rows), len(rows)
        lo, hi = wilson(k, n)
        rates.append(k / n if n else 0.0)
        lower.append((k / n if n else 0.0) - lo)
        upper.append(hi - (k / n if n else 0.0))
    x = np.arange(len(methods))
    bars = ax.bar(x, rates, color=colors, width=.68)
    ax.errorbar(x, rates, yerr=[lower, upper], fmt="none", ecolor="#222222", capsize=5, lw=1.4)
    for bar, method in zip(bars, methods):
        k, n = sum(r["success"] for r in groups[method]), len(groups[method])
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + .025,
                f"{k/n:.0%} ({k}/{n})", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(x, methods, rotation=13, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("PushT goal success rate")
    ax.set_title(f"DynPushT2D action-chunk selection ({len(groups[methods[0]])} held-out scenes)")
    ax.text(.01, .98, "Bars show rate; whiskers show 95% Wilson intervals", transform=ax.transAxes,
            va="top", fontsize=9, color="#444444")
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(out / "success_comparison.png", dpi=190)
    plt.close(fig)

    budget = int(config["episode_steps"])
    chunk = int(config["execute_steps"])
    budgets = np.arange(chunk, budget + 1, chunk)
    fig, ax = plt.subplots(figsize=(8, 5.2))
    curves = [
        ("Unguided (random candidate)", "#888888", "--"),
        ("Approx. terminal-state scorer", "#59A14F", ":"),
        ("Learned chunk critic", "#2878B5", "-"),
    ]
    for method, color, style in curves:
        rows = groups[method]
        counts = [sum(r["success"] and r["success_step"] <= b for r in rows) for b in budgets]
        n = len(rows)
        means = np.asarray(counts) / max(1, n)
        intervals = np.asarray([wilson(k, n) for k in counts])
        ax.step(budgets, means, where="post", label=method, color=color, linestyle=style, linewidth=2.5)
        ax.fill_between(budgets, intervals[:, 0], intervals[:, 1], step="post", color=color, alpha=.12)
    ax.set(xlim=(0, budget), ylim=(0, 1), xlabel="Environment action-step budget $T$",
           ylabel="Fraction succeeding by step budget $T$",
           title="DynPushT2D: success versus action-step budget")
    ax.text(.01, .98, "Shading shows 95% Wilson intervals", transform=ax.transAxes,
            va="top", fontsize=9, color="#444444")
    ax.grid(alpha=.25)
    ax.legend(loc="upper left", bbox_to_anchor=(0, .90))
    fig.tight_layout()
    fig.savefig(out / "success_by_step_budget.png", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results_dir", nargs="?", default="results_pusht")
    plot_results(parser.parse_args().results_dir)
