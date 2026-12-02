"""Double DQN over (state, candidate) pairs, trained on simulated sessions.

gamma = 0 gives a learned *myopic* recommender (it regresses the immediate
watch ratio); gamma > 0 optimizes discounted session value. Everything else
(architecture, features, data, exploration, budget) is identical, so the
comparison isolates the effect of planning over the session.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

from .env import SessionEnv
from .models import QNet, QPolicy
from .pipeline import Setup, evaluate


class TorchItems:
    """Builds candidate item features in torch from (user, hist).
    Must match Featurizer.items exactly (checked in tests)."""

    def __init__(self, setup: Setup):
        f = setup.feat
        self.cands = torch.as_tensor(setup.cands)                       # [U, K]
        self.score = torch.as_tensor(np.take_along_axis(
            setup.mf.score(np.arange(setup.world.n_users)), setup.cands, axis=1)).float()
        self.cat = torch.as_tensor(setup.world.item_cat)
        self.onehot = torch.as_tensor(f.cat_onehot)
        self.V = torch.as_tensor(setup.mf.V)
        self.C = f.C
        self.d_u = setup.mf.U.shape[1]

    def __call__(self, users, s):
        c = self.cands[users]
        hist = s[:, self.d_u:self.d_u + self.C]                         # already /3
        hist_same = torch.gather(hist, 1, self.cat[c])
        x = torch.cat([self.onehot[c], self.V[c], self.score[users][..., None], hist_same[..., None]], dim=2)
        return x, c


class Replay:
    def __init__(self, cap, d_state, K):
        self.cap, self.n, self.i = cap, 0, 0
        self.u = np.zeros(cap, np.int64); self.a = np.zeros(cap, np.int64)
        self.r = np.zeros(cap, np.float32); self.d = np.zeros(cap, np.float32)
        self.s = np.zeros((cap, d_state), np.float32); self.s2 = np.zeros((cap, d_state), np.float32)
        self.m = np.zeros((cap, K), bool); self.m2 = np.zeros((cap, K), bool)

    def add(self, u, s, m, a, r, s2, m2, d):
        n = len(u)
        idx = (self.i + np.arange(n)) % self.cap
        self.u[idx], self.s[idx], self.m[idx], self.a[idx] = u, s, m, a
        self.r[idx], self.s2[idx], self.m2[idx], self.d[idx] = r, s2, m2, d
        self.i = (self.i + n) % self.cap
        self.n = min(self.n + n, self.cap)

    def sample(self, bs, rng):
        j = rng.integers(0, self.n, bs)
        t = lambda x: torch.as_tensor(x[j])
        return t(self.u), t(self.s), t(self.a), t(self.r), t(self.s2), t(self.m2), t(self.d)


def train_dqn(setup: Setup, gamma: float, seed: int = 0, total_steps: int = 300_000,
              n_envs: int = 128, batch: int = 128, lr: float = 1e-3, tau: float = 0.01,
              updates_per_step: int = 2, eps_end: float = 0.05, eps_frac: float = 0.4,
              eval_every: int = 25_000, val_users=None, log=print, threads: int = 1):
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    feat = setup.feat
    K = setup.cands.shape[1]
    net = QNet(feat.d_state, feat.d_item, setup.world.n_items)
    tgt = copy.deepcopy(net)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    items = TorchItems(setup)
    buf = Replay(200_000, feat.d_state, K)
    policy = QPolicy(net, feat, f"DQN (gamma={gamma})", eps=1.0, rng=rng)

    train_users = setup.train_users
    env = SessionEnv(setup.world, setup.cands, rng)
    steps, updates, t0 = 0, 0, time.time()
    curve = []
    next_eval = 0
    while steps < total_steps:
        env.reset(rng.choice(train_users, n_envs, replace=True))
        while not env.done.all() and steps < total_steps:
            policy.eps = max(eps_end, 1.0 - (1.0 - eps_end) * steps / (eps_frac * total_steps))
            s = feat.state(env); m = env.mask.copy()
            a = policy.act(env)
            r, newly_done, alive = env.step(a)
            s2 = feat.state(env); m2 = env.mask.copy()
            al = np.flatnonzero(alive)
            buf.add(env.users[al], s[al], m[al], a[al], r[al], s2[al], m2[al], newly_done[al].astype(np.float32))
            steps += len(al)

            if buf.n >= 5_000:
                for _ in range(updates_per_step):
                    u, sb, ab, rb, s2b, m2b, db = buf.sample(batch, rng)
                    x, c = items(u, sb)
                    q = net(sb, x, c).gather(1, ab[:, None]).squeeze(1)
                    with torch.no_grad():
                        if gamma > 0:
                            x2, _ = items(u, s2b)
                            q2_online = net(s2b, x2, c).masked_fill(~m2b, -1e9)
                            a2 = q2_online.argmax(1, keepdim=True)
                            q2 = tgt(s2b, x2, c).gather(1, a2).squeeze(1)
                            has_next = m2b.any(1).float()
                            y = rb + gamma * (1 - db) * has_next * q2
                        else:
                            y = rb
                    loss = F.smooth_l1_loss(q, y)
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                    opt.step(); updates += 1
                    with torch.no_grad():
                        for p, pt in zip(net.parameters(), tgt.parameters()):
                            pt.mul_(1 - tau).add_(tau * p)

            if val_users is not None and steps >= next_eval:
                next_eval += eval_every
                ev = QPolicy(net, feat, policy.name)
                mm = evaluate(setup, ev, users=val_users, reps=1, seed=999)
                row = {"steps": steps, "session_return": float(mm["session_return"].mean()),
                       "per_step_reward": float(mm["per_step_reward"].mean()),
                       "session_length": float(mm["session_length"].mean())}
                curve.append(row)
                log(f"  [{policy.name} seed={seed}] steps={steps:>7d} upd={updates:>6d} eps={policy.eps:.2f} "
                    f"val_return={row['session_return']:.2f} len={row['session_length']:.1f} "
                    f"step_r={row['per_step_reward']:.3f} ({time.time()-t0:.0f}s)")
    return QPolicy(net, feat, policy.name), curve
