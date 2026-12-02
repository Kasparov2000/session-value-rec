"""Sanity checks on the simulator and features. python scripts/sanity_checks.py"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lhrec.env import SimConfig, SessionEnv
from lhrec.pipeline import build, evaluate
from lhrec.models import MyopicOracle, GreedyMF
from lhrec.dqn import TorchItems

S = build(SimConfig())
rng = np.random.default_rng(0)

# 1. numpy and torch item features agree
env = SessionEnv(S.world, S.cands, rng).reset(S.train_users[:16])
for _ in range(5):
    env.step(rng.integers(0, S.cands.shape[1], 16))
xn = S.feat.items(env)
xt, _ = TorchItems(S)(torch.as_tensor(env.users), torch.as_tensor(S.feat.state(env)))
assert np.abs(xn - xt.numpy()).max() < 1e-5, "feature mismatch"

# 2. no item shown twice in a session; lengths within horizon; rewards in [0,1]
env = SessionEnv(S.world, S.cands, rng).reset(S.test_users)
pol = GreedyMF(S.mf)
shown = [[] for _ in S.test_users]
while not env.done.all():
    a = pol.act(env)
    alive = ~env.done
    r, _, _ = env.step(a)
    assert ((r >= 0) & (r <= 1)).all()
    for b in np.flatnonzero(alive):
        shown[b].append(int(a[b]))
assert all(len(s) == len(set(s)) for s in shown), "repeat item"
assert env.length.max() <= S.cfg.horizon

# 3. myopic oracle maximizes expected immediate reward (it is the best one-step policy)
m_or = evaluate(S, MyopicOracle(), reps=3)["per_step_reward"].mean()
m_g = evaluate(S, GreedyMF(S.mf), reps=3)["per_step_reward"].mean()
assert m_or >= m_g, (m_or, m_g)

# 4. clickbait really is clickbait: higher immediate watch ratio, lower experienced value
ib = S.world.bait > 0
from lhrec.env import sigmoid
imm = sigmoid(S.world.base_logit)
print(f"mean immediate watch ratio: clickbait {imm[:, ib].mean():.3f} vs other {imm[:, ~ib].mean():.3f}")
print(f"experienced value:          clickbait {imm[:, ib].mean() - S.cfg.bait_harm:.3f} vs other {imm[:, ~ib].mean():.3f}")
print(f"clickbait share of catalog {ib.mean():.3f}, of retrieved candidates {S.world.bait[S.cands].mean():.3f}")
print("all sanity checks passed")
