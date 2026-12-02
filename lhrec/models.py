"""Retriever (matrix factorization on logged data), feature builders,
baseline policies and the Q-network."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


# ----------------------------------------------------------------------------
# Matrix factorization "next-click" model trained on logged immediate rewards
# ----------------------------------------------------------------------------
class MF:
    def __init__(self, U, V, bu, bi, mu):
        self.U, self.V, self.bu, self.bi, self.mu = U, V, bu, bi, mu

    def score(self, users, items=None):
        if items is None:
            return self.mu + self.bu[users][:, None] + self.bi[None, :] + self.U[users] @ self.V.T
        return self.mu + self.bu[users][:, None] + self.bi[items] + np.einsum("bd,bkd->bk", self.U[users], self.V[items])


def train_mf(users, items, r, n_users, n_items, d=16, epochs=30, lr=0.02, wd=1e-4, seed=0):
    torch.manual_seed(seed)
    u = torch.as_tensor(users, dtype=torch.long)
    i = torch.as_tensor(items, dtype=torch.long)
    y = torch.as_tensor(r, dtype=torch.float32)
    U = nn.Embedding(n_users, d); V = nn.Embedding(n_items, d)
    bu = nn.Embedding(n_users, 1); bi = nn.Embedding(n_items, 1)
    for e in (U, V):
        nn.init.normal_(e.weight, 0, 0.05)
    for e in (bu, bi):
        nn.init.zeros_(e.weight)
    mu = float(y.mean())
    params = [*U.parameters(), *V.parameters(), *bu.parameters(), *bi.parameters()]
    opt = torch.optim.Adam(params, lr=lr)
    n = len(y)
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g)
        for s in range(0, n, 4096):
            b = perm[s:s + 4096]
            pred = mu + bu(u[b]).squeeze(-1) + bi(i[b]).squeeze(-1) + (U(u[b]) * V(i[b])).sum(-1)
            loss = ((pred - y[b]) ** 2).mean() + wd * ((U(u[b]) ** 2).sum(-1) + (V(i[b]) ** 2).sum(-1)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred = mu + bu(u).squeeze(-1) + bi(i).squeeze(-1) + (U(u) * V(i)).sum(-1)
        rmse = float(((pred - y) ** 2).mean().sqrt())
    f = lambda e: e.weight.detach().numpy().astype(np.float32)
    return MF(f(U), f(V), f(bu)[:, 0], f(bi)[:, 0], mu), rmse


def retrieve_candidates(mf: MF, k: int):
    """Top-k items per user by MF predicted watch ratio (the retriever)."""
    users = np.arange(mf.U.shape[0])
    S = mf.score(users)
    return np.argsort(-S, axis=1)[:, :k]


# ----------------------------------------------------------------------------
# Features (only observable quantities)
# ----------------------------------------------------------------------------
class Featurizer:
    def __init__(self, mf: MF, item_cat: np.ndarray, n_cats: int, horizon: int):
        self.mf, self.item_cat, self.C, self.T = mf, item_cat, n_cats, horizon
        self.cat_onehot = np.eye(n_cats, dtype=np.float32)[item_cat]

    @property
    def d_state(self):
        return self.mf.U.shape[1] + self.C + 3

    @property
    def d_item(self):
        return self.C + self.mf.V.shape[1] + 2

    def state(self, env):
        return np.concatenate([
            self.mf.U[env.users],
            env.hist / 3.0,
            env.ema_r[:, None], env.last_r[:, None],
            (env.t / self.T)[:, None].astype(np.float32),
        ], axis=1).astype(np.float32)

    def items(self, env):
        c = env.cands
        mf_score = self.mf.score(env.users, c)
        hist_same = np.take_along_axis(env.hist, self.item_cat[c], axis=1) / 3.0
        return np.concatenate([
            self.cat_onehot[c], self.mf.V[c], mf_score[..., None], hist_same[..., None],
        ], axis=2).astype(np.float32)


# ----------------------------------------------------------------------------
# Baseline policies. Each returns an index into the candidate list.
# ----------------------------------------------------------------------------
def _masked_argmax(scores, mask):
    s = np.where(mask, scores, -np.inf)
    return s.argmax(axis=1)


class RandomPolicy:
    name = "Random"
    def __init__(self, rng): self.rng = rng
    def act(self, env):
        s = self.rng.random(env.cands.shape)
        return _masked_argmax(s, env.mask)


class PopularityPolicy:
    name = "Popularity"
    def __init__(self, item_pop): self.pop = item_pop
    def act(self, env):
        return _masked_argmax(self.pop[env.cands], env.mask)


class GreedyMF:
    """Classic next-click recommender: highest predicted watch ratio."""
    name = "Greedy (MF)"
    def __init__(self, mf): self.mf = mf
    def act(self, env):
        return _masked_argmax(self.mf.score(env.users, env.cands), env.mask)


class GreedyDiverse:
    """Greedy MF with an MMR-style penalty on recently shown categories."""
    def __init__(self, mf, item_cat, lam):
        self.mf, self.item_cat, self.lam = mf, item_cat, lam
        self.name = f"Greedy + diversity"
    def act(self, env):
        s = self.mf.score(env.users, env.cands)
        h = np.take_along_axis(env.hist, self.item_cat[env.cands], axis=1)
        return _masked_argmax(s - self.lam * h, env.mask)


class MyopicOracle:
    """Knows the true expected immediate watch ratio including hidden
    boredom. The best any one-step (next-click) policy can do."""
    name = "Myopic oracle"
    def act(self, env):
        return _masked_argmax(env.expected_immediate(), env.mask)


# ----------------------------------------------------------------------------
# Q-network: scores (state, candidate item) pairs
# ----------------------------------------------------------------------------
class QNet(nn.Module):
    def __init__(self, d_state, d_item, n_items, d_emb=8, hidden=128):
        super().__init__()
        self.item_emb = nn.Embedding(n_items, d_emb)
        nn.init.normal_(self.item_emb.weight, 0, 0.01)
        # First layer is split into a state part and an item part so the state
        # projection is computed once per session rather than once per candidate.
        # Mathematically identical to Linear(concat(s, x, emb)).
        self.l_state = nn.Linear(d_state, hidden)
        self.l_item = nn.Linear(d_item + d_emb, hidden, bias=False)
        self.head = nn.Sequential(
            nn.ReLU(), nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 1),
        )

    def forward(self, s, x, ids):
        """s: [B, ds], x: [B, K, di], ids: [B, K] -> Q [B, K]"""
        h = self.l_state(s)[:, None, :] + self.l_item(torch.cat([x, self.item_emb(ids)], dim=-1))
        return self.head(h).squeeze(-1)


class QPolicy:
    def __init__(self, net, feat, name, eps=0.0, rng=None):
        self.net, self.feat, self.name, self.eps = net, feat, name, eps
        self.rng = rng or np.random.default_rng(0)

    @torch.no_grad()
    def act(self, env):
        s = torch.as_tensor(self.feat.state(env))
        x = torch.as_tensor(self.feat.items(env))
        q = self.net(s, x, torch.as_tensor(env.cands)).numpy()
        a = _masked_argmax(q, env.mask)
        if self.eps > 0:
            rnd = _masked_argmax(self.rng.random(env.cands.shape), env.mask)
            explore = self.rng.random(len(a)) < self.eps
            a = np.where(explore, rnd, a)
        return a
