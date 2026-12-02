"""Re-evaluate every policy from saved checkpoints (independent of training
logs), compute detailed metrics and survival curves, and write
results/analysis_<mode>.json plus a markdown table.

  python scripts/analyze.py [--mode synthetic]
"""
from __future__ import annotations

import argparse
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
from lhrec.models import (RandomPolicy, PopularityPolicy, GreedyMF, GreedyDiverse,
                          MyopicOracle, QNet, QPolicy)

RES = os.path.join(ROOT, "results")
METRICS = ["session_return", "session_length", "per_step_reward", "category_diversity", "clickbait_share"]


def ci95(x):
    x = np.asarray(x, float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def main(mode):
    torch.set_num_threads(2)
    main_json = json.load(open(os.path.join(RES, f"main_{mode}.json")))
    cfg = SimConfig(**main_json["config"])
    S = build(cfg)
    lam = main_json["baselines"]["_diversity_lambda"]
    T = cfg.horizon
    rows = {}

    def record(name, ms):
        """ms: list of metric dicts, one per training seed (or one for baselines)."""
        per_seed = {k: [float(m[k].mean()) for m in ms] for k in METRICS}
        allm = {k: np.concatenate([m[k] for m in ms]) for k in METRICS}
        lengths = allm["session_length"]
        surv = [float((lengths >= t).mean()) for t in range(1, T + 1)]
        rows[name] = {
            "mean": {k: float(allm[k].mean()) for k in METRICS},
            "ci95_sessions": {k: float(ci95(allm[k])) for k in METRICS},
            "seed_means": per_seed,
            "seed_std": {k: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0 for k, v in per_seed.items()},
            "survival": surv,
            "n_sessions": int(len(lengths)),
        }

    for p in [RandomPolicy(np.random.default_rng(0)), PopularityPolicy(S.item_pop), GreedyMF(S.mf),
              GreedyDiverse(S.mf, S.world.item_cat, lam), MyopicOracle()]:
        record(p.name, [evaluate(S, p, reps=5)])

    ckpts = sorted(glob.glob(os.path.join(RES, f"main_{mode}_dqn_g*_s*.pt")))
    by_gamma = {}
    for c in ckpts:
        g, s = re.search(r"_g([\d.]+)_s(\d+)\.pt", c).groups()
        by_gamma.setdefault(float(g), []).append(c)
    for g, cs in sorted(by_gamma.items()):
        ms = []
        for c in cs:
            net = QNet(S.feat.d_state, S.feat.d_item, S.world.n_items)
            net.load_state_dict(torch.load(c))
            net.eval()
            ms.append(evaluate(S, QPolicy(net, S.feat, f"DQN g={g}"), reps=5))
        record(f"DQN (gamma={g:g})", ms)

    out = {"mode": mode, "diversity_lambda": lam, "mf_rmse": main_json["mf_rmse"],
           "n_test_users": len(S.test_users), "policies": rows,
           "curves": {str(r["gamma"]) + "_" + str(r["seed"]): r["curve"] for r in main_json["dqn"]},
           "train_seconds": [r["train_seconds"] for r in main_json["dqn"]]}
    json.dump(out, open(os.path.join(RES, f"analysis_{mode}.json"), "w"), indent=1)

    hdr = "| Policy | Session return | Session length | Per-step watch ratio | Category diversity | Clickbait share |"
    lines = [hdr, "|" + "---|" * 6]
    for name, r in rows.items():
        cells = []
        for k in METRICS:
            sd = r["seed_std"][k]
            extra = f" ± {sd:.2f} (seeds)" if sd > 0 and k == "session_return" else ""
            cells.append(f"{r['mean'][k]:.3f}{extra}" if k != "session_return" else f"{r['mean'][k]:.2f}{extra}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    open(os.path.join(RES, f"table_{mode}.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="synthetic")
    main(ap.parse_args().mode)
