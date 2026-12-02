"""Main experiment: baselines vs learned myopic (gamma=0) vs session-value DQN.

Usage:
  python scripts/run_experiments.py main   [--mode synthetic|kuairec] [--steps N] [--seeds 0 1 2]
  python scripts/run_experiments.py sweep  [--steps N]      # vary clickbait harm
Writes JSON to results/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

from lhrec.env import SimConfig
from lhrec.pipeline import build, evaluate, summarize
from lhrec.models import RandomPolicy, PopularityPolicy, GreedyMF, GreedyDiverse, MyopicOracle
from lhrec.dqn import train_dqn

RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
EVAL_REPS = 5


def baselines(S):
    # tune the diversity penalty on validation users only
    best = None
    for lam in (0.02, 0.05, 0.1, 0.2, 0.4):
        r = evaluate(S, GreedyDiverse(S.mf, S.world.item_cat, lam), users=S.val_users, reps=3, seed=7)["session_return"].mean()
        if best is None or r > best[1]:
            best = (lam, r)
    pols = [RandomPolicy(np.random.default_rng(0)), PopularityPolicy(S.item_pop), GreedyMF(S.mf),
            GreedyDiverse(S.mf, S.world.item_cat, best[0]), MyopicOracle()]
    out = {}
    for p in pols:
        m = evaluate(S, p, reps=EVAL_REPS)
        out[p.name] = {"summary": summarize(m), "session_return": m["session_return"].tolist()}
    out["_diversity_lambda"] = best[0]
    return out


def one_dqn(args):
    cfg_dict, gamma, seed, steps, tag = args
    torch.set_num_threads(1)
    S = build(SimConfig(**cfg_dict))
    lines = []
    log = lambda s: (lines.append(s), print(s, flush=True))
    t = time.time()
    pol, curve = train_dqn(S, gamma=gamma, seed=seed, total_steps=steps, val_users=S.val_users,
                           eval_every=max(steps // 12, 1), log=log, threads=1)
    m = evaluate(S, pol, reps=EVAL_REPS)
    torch.save(pol.net.state_dict(), os.path.join(RES, f"{tag}_dqn_g{gamma}_s{seed}.pt"))
    return {"gamma": gamma, "seed": seed, "train_seconds": time.time() - t, "curve": curve,
            "summary": summarize(m), "session_return": m["session_return"].tolist()}


def main_exp(a):
    cfg = SimConfig(mode=a.mode)
    S = build(cfg)
    tag = f"main_{a.mode}"
    print(f"world: {S.world.n_users} users x {S.world.n_items} items, MF rmse={S.mf_rmse:.4f}", flush=True)
    res = {"config": cfg.to_dict(), "mf_rmse": S.mf_rmse, "categories": S.cat_names,
           "n_train_users": len(S.train_users), "n_val_users": len(S.val_users), "n_test_users": len(S.test_users),
           "baselines": baselines(S)}
    for k, v in res["baselines"].items():
        if not k.startswith("_"):
            print(f"{k:22s} return={v['summary']['session_return'][0]:.2f}", flush=True)
    jobs = [(cfg.to_dict(), g, s, a.steps, tag) for g in a.gammas for s in a.seeds]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res["dqn"] = list(ex.map(one_dqn, jobs))
    json.dump(res, open(os.path.join(RES, f"{tag}.json"), "w"))
    print("saved", flush=True)


def sweep_exp(a):
    out = []
    jobs, settings = [], []
    for harm in a.harms:
        cfg = SimConfig(bait_harm=harm)
        S = build(cfg)
        b = {}
        for p in (GreedyMF(S.mf), MyopicOracle()):
            b[p.name] = summarize(evaluate(S, p, reps=EVAL_REPS))
        settings.append({"bait_harm": harm, "baselines": b})
        for g in a.gammas:
            jobs.append((cfg.to_dict(), g, 0, a.steps, f"sweep_h{harm}"))
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        runs = list(ex.map(one_dqn, jobs))
    for st in settings:
        st["dqn"] = [{"gamma": r["gamma"], "summary": r["summary"]} for r, j in zip(runs, jobs) if j[0]["bait_harm"] == st["bait_harm"]]
        out.append(st)
    json.dump(out, open(os.path.join(RES, "sweep_bait_harm.json"), "w"))
    print("saved", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["main", "sweep"])
    ap.add_argument("--mode", default="synthetic")
    ap.add_argument("--steps", type=int, default=400_000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.0, 0.5, 0.9])
    ap.add_argument("--harms", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75])
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    main_exp(a) if a.which == "main" else sweep_exp(a)
