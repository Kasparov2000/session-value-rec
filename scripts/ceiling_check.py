"""Diagnostic upper reference: the myopic oracle with clickbait removed by its
hidden label. Not a fair policy; it shows how much room is left.
python scripts/ceiling_check.py"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lhrec.env import SimConfig
from lhrec.pipeline import build, evaluate, summarize


class NoBaitOracle:
    name = "Oracle, never clickbait (diagnostic)"
    def __init__(self, bait): self.bait = bait
    def act(self, env):
        s = env.expected_immediate() - 10 * self.bait[env.cands]
        return np.where(env.mask, s, -np.inf).argmax(1)


import argparse
ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="synthetic")
MODE = ap.parse_args().mode
S = build(SimConfig(mode=MODE))
m = summarize(evaluate(S, NoBaitOracle(S.world.bait), reps=5))
print({k: round(v[0], 3) for k, v in m.items()})
json.dump({k: v[0] for k, v in m.items()}, open(os.path.join(os.path.dirname(__file__), "..", "results", "ceiling_check.json" if MODE == "synthetic" else f"ceiling_check_{MODE}.json"), "w"))
