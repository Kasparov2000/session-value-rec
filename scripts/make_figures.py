"""Figures for the report, from results/analysis_<mode>.json and
results/sweep_bait_harm.json.  python scripts/make_figures.py [--mode synthetic]"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
BASE = "#b9b8b2"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight", "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlecolor": INK, "legend.frameon": False,
})


def color_for(name):
    if name.startswith("DQN (gamma=0)"):
        return ORANGE
    if name.startswith("DQN (gamma=0.9)"):
        return BLUE
    if name.startswith("DQN"):
        return AQUA
    return BASE


def fig_returns(A):
    P = A["policies"]
    names = list(P)
    means = [P[n]["mean"]["session_return"] for n in names]
    err = [P[n]["seed_std"]["session_return"] if P[n]["seed_std"]["session_return"] > 0
           else P[n]["ci95_sessions"]["session_return"] for n in names]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    y = np.arange(len(names))[::-1]
    ax.barh(y, means, height=0.62, color=[color_for(n) for n in names], xerr=err,
            error_kw=dict(ecolor=INK2, lw=1, capsize=2))
    for yi, m in zip(y, means):
        ax.text(m + max(means) * 0.02 + 0.4, yi, f"{m:.1f}", va="center", color=INK, fontsize=9)
    ax.set_yticks(y, names)
    ax.set_xlabel("Total watch ratio per session (higher is better)")
    ax.set_title("Session value by policy (held-out users)", loc="left")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(means) * 1.18)
    fig.savefig(os.path.join(FIG, "fig1_session_return.png")); plt.close(fig)


def fig_tradeoff(A):
    P = A["policies"]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for n, r in P.items():
        x, yv = r["mean"]["per_step_reward"], r["mean"]["session_return"]
        c = color_for(n)
        ax.scatter([x], [yv], s=70, color=c, edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(n, (x, yv), xytext=(6, 4), textcoords="offset points", fontsize=8.5, color=INK2)
    ax.set_xlabel("Mean watch ratio per recommendation (the next-click metric)")
    ax.set_ylabel("Total watch ratio per session")
    ax.set_title("Optimizing the next click is not optimizing the session", loc="left")
    fig.savefig(os.path.join(FIG, "fig2_tradeoff.png")); plt.close(fig)


def fig_survival(A):
    P = A["policies"]
    pick = ["Greedy (MF)", "Myopic oracle", "DQN (gamma=0)", "DQN (gamma=0.9)"]
    style = {"Greedy (MF)": (MUTED, "--"), "Myopic oracle": (INK2, ":"),
             "DQN (gamma=0)": (ORANGE, "-"), "DQN (gamma=0.9)": (BLUE, "-")}
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for n in pick:
        if n not in P:
            continue
        s = P[n]["survival"]
        c, ls = style[n]
        ax.plot(np.arange(1, len(s) + 1), s, color=c, ls=ls, lw=2, label=n)
    ax.set_xlabel("Recommendation number in session")
    ax.set_ylabel("Share of sessions still active")
    ax.set_ylim(0, 1.02)
    ax.set_title("User retention within a session", loc="left")
    ax.legend(loc="upper right")
    fig.savefig(os.path.join(FIG, "fig3_survival.png")); plt.close(fig)


def fig_curves(A):
    C = A["curves"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    gammas = sorted({k.split("_")[0] for k in C}, key=float)
    cmap = {"0.0": ORANGE, "0.5": AQUA, "0.9": BLUE}
    for g in gammas:
        runs = [C[k] for k in C if k.split("_")[0] == g]
        n = min(len(r) for r in runs)
        x = np.array([r[i]["steps"] for i in range(n) for r in runs[:1]])
        Y = np.array([[r[i]["session_return"] for i in range(n)] for r in runs])
        m, sd = Y.mean(0), Y.std(0)
        c = cmap.get(g, MUTED)
        ax.plot(x / 1000, m, color=c, lw=2, label=f"DQN gamma={float(g):g}")
        ax.fill_between(x / 1000, m - sd, m + sd, color=c, alpha=0.15, lw=0)
    ax.set_xlabel("Environment steps (thousands)")
    ax.set_ylabel("Validation session return")
    ax.set_title("Training curves (mean ± std over seeds)", loc="left")
    ax.legend(loc="lower right")
    fig.savefig(os.path.join(FIG, "fig4_learning_curves.png")); plt.close(fig)


def fig_sweep():
    p = os.path.join(RES, "sweep_bait_harm.json")
    if not os.path.exists(p):
        return
    SW = json.load(open(p))
    h = [s["bait_harm"] for s in SW]
    series = {
        "Greedy (MF)": ([s["baselines"]["Greedy (MF)"]["session_return"][0] for s in SW], MUTED, "--"),
        "Myopic oracle": ([s["baselines"]["Myopic oracle"]["session_return"][0] for s in SW], INK2, ":"),
    }
    for g, c in ((0.0, ORANGE), (0.9, BLUE)):
        series[f"DQN (gamma={g:g})"] = ([next(d["summary"]["session_return"][0] for d in s["dqn"] if d["gamma"] == g) for s in SW], c, "-")
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for n, (v, c, ls) in series.items():
        ax.plot(h, v, color=c, ls=ls, lw=2, marker="o", ms=6, mec="white", mew=1.5, label=n)
    ax.set_xlabel("Clickbait harm to satisfaction (bait_harm)")
    ax.set_ylabel("Session return")
    ax.set_xticks(h)
    ax.set_title("The planning advantage grows with hidden long-term cost", loc="left")
    ax.legend(loc="upper right")
    fig.savefig(os.path.join(FIG, "fig5_sweep_bait_harm.png")); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="synthetic")
    mode = ap.parse_args().mode
    if mode != "synthetic":
        FIG = os.path.join(FIG, mode)
        os.makedirs(FIG, exist_ok=True)
    A = json.load(open(os.path.join(RES, f"analysis_{mode}.json")))
    fig_returns(A); fig_tradeoff(A); fig_survival(A); fig_curves(A)
    if mode == "synthetic":
        fig_sweep()
    print("figures written to", FIG)
