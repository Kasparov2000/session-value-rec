"""Paired, user-level comparison of session return between policies on the
held-out test users, with a bootstrap 95% CI over users.
python scripts/paired_stats.py [--mode synthetic|kuairec] -> results/paired_stats[_kuairec].json"""
import glob
import json
import os
import re
import sys

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from lhrec.env import SimConfig
from lhrec.pipeline import build, evaluate
from lhrec.models import GreedyMF, GreedyDiverse, MyopicOracle, QNet, QPolicy

RES = os.path.join(ROOT, "results")
REPS = 5


def per_user(S, pol):
    m = evaluate(S, pol, reps=REPS)["session_return"]
    return m.reshape(REPS, len(S.test_users)).mean(0)


def main(mode="synthetic"):
    torch.set_num_threads(2)
    J = json.load(open(os.path.join(RES, f"main_{mode}.json")))
    S = build(SimConfig(**J["config"]))
    lam = J["baselines"]["_diversity_lambda"]
    U = {"Greedy (MF)": per_user(S, GreedyMF(S.mf)),
         "Greedy + diversity": per_user(S, GreedyDiverse(S.mf, S.world.item_cat, lam)),
         "Myopic oracle": per_user(S, MyopicOracle())}
    for g in ("0.0", "0.9"):
        vals = []
        for c in sorted(glob.glob(os.path.join(RES, f"main_{mode}_dqn_g{g}_s*.pt"))):
            net = QNet(S.feat.d_state, S.feat.d_item, S.world.n_items)
            net.load_state_dict(torch.load(c)); net.eval()
            vals.append(per_user(S, QPolicy(net, S.feat, "q")))
        U[f"DQN (gamma={float(g):g})"] = np.mean(vals, 0)
    rng = np.random.default_rng(0)
    ref = U["DQN (gamma=0.9)"]
    out = {}
    for name, v in U.items():
        if name == "DQN (gamma=0.9)":
            continue
        d = ref - v
        boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
        out[name] = {"mean_diff": float(d.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                     "rel_gain_pct": float(100 * d.mean() / v.mean()), "users_better_pct": float(100 * (d > 0).mean())}
        print(f"DQN0.9 - {name:20s} diff={d.mean():+.2f} CI[{out[name]['ci95'][0]:+.2f},{out[name]['ci95'][1]:+.2f}] "
              f"gain={out[name]['rel_gain_pct']:+.1f}% users_better={out[name]['users_better_pct']:.0f}%")
    json.dump(out, open(os.path.join(RES, "paired_stats.json" if mode == "synthetic" else f"paired_stats_{mode}.json"), "w"), indent=1)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="synthetic")
    main(ap.parse_args().mode)
