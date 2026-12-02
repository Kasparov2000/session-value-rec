"""Session-level user simulator for long-horizon recommendation.

Each episode is one user session. At every step the recommender shows one
item from the user's candidate set; the user returns a watch ratio r in [0, 1]
(the immediate, "next-click" signal) and then either keeps scrolling or leaves.

Hidden session dynamics (not observed by the recommender):
  * boredom   b[c]  rises by 1 each time category c is shown and decays by
                    `boredom_decay` per step; it lowers engagement with that
                    category by `boredom_beta * b[c]` logits.
  * satisfaction s  an EMA of experienced value. Clickbait items inflate the
                    immediate watch ratio but subtract `bait_harm` from the
                    value the user actually experiences.
  * exit            after each item the user leaves with probability
                    sigmoid(exit_k * (exit_theta - s)); sessions cap at T.

So the policy that maximizes the immediate watch ratio (clickbait, and the
user's single favourite category over and over) is not the policy that
maximizes total watch time over the session.

Two world modes:
  * synthetic : user/item affinities from a latent-factor model over real
                KuaiRec video categories.
  * kuairec   : base affinities are the real KuaiRec small_matrix watch
                ratios (fully observed user x item), dynamics as above.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    return np.log(p) - np.log1p(-p)


@dataclass
class SimConfig:
    n_users: int = 1000
    n_items: int = 1000
    n_cats: int = 20
    d_latent: int = 8
    liked_cats: int = 3
    bait_frac: float = 0.10
    bait_boost: float = 0.8      # logit boost to immediate watch ratio
    bait_harm: float = 0.5       # subtracted from experienced value
    boredom_beta: float = 0.5
    boredom_decay: float = 0.8
    sat_alpha: float = 0.25
    sat_init: float = 0.6
    exit_k: float = 10.0
    exit_theta: float = 0.30
    noise: float = 0.08
    horizon: int = 40
    n_candidates: int = 100
    n_logged: int = 150          # random exposures per user for the logged dataset
    mode: str = "synthetic"      # or "kuairec"
    seed: int = 0

    def to_dict(self):
        return asdict(self)


class World:
    """Static ground truth: users, items, base affinities, clickbait flags."""

    def __init__(self, cfg: SimConfig, item_cat: np.ndarray, W: np.ndarray | None = None):
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        self.item_cat = item_cat.astype(np.int64)
        n_items = len(item_cat)
        C = cfg.n_cats
        self.bait = (rng.random(n_items) < cfg.bait_frac).astype(np.float32)

        if cfg.mode == "kuairec":
            assert W is not None, "kuairec mode needs the small_matrix array"
            n_users = W.shape[0]
            Wf = W.copy()
            row_mean = np.nanmean(Wf, axis=1, keepdims=True)
            Wf = np.where(np.isnan(Wf), row_mean, Wf)
            m = np.clip(Wf / 1.5, 0.02, 0.98)
            base = logit(m)
        else:
            n_users = cfg.n_users
            cat_pop = np.bincount(self.item_cat, minlength=C).astype(float) + 1
            cat_pop /= cat_pop.sum()
            aff_cat = rng.normal(-0.6, 0.5, size=(n_users, C))
            for u in range(n_users):
                liked = rng.choice(C, size=cfg.liked_cats, replace=False, p=cat_pop)
                aff_cat[u, liked] += rng.normal(1.6, 0.3, size=cfg.liked_cats)
            z = rng.normal(size=(n_users, cfg.d_latent))
            v = rng.normal(size=(n_items, cfg.d_latent))
            taste = 0.6 * (z @ v.T) / np.sqrt(cfg.d_latent)
            quality = rng.normal(0, 0.4, size=n_items)
            base = -0.4 + aff_cat[:, self.item_cat] + taste + quality[None, :]
        self.base_logit = (base + cfg.bait_boost * self.bait[None, :]).astype(np.float32)
        self.n_users, self.n_items = self.base_logit.shape

    def logged_dataset(self, rng: np.random.Generator):
        """Uniform-random exposures at session start (no boredom), like a
        randomized logging policy. Returns arrays (users, items, rewards)."""
        n = self.cfg.n_logged
        users = np.repeat(np.arange(self.n_users), n)
        items = np.concatenate([rng.choice(self.n_items, n, replace=False) for _ in range(self.n_users)])
        mean = sigmoid(self.base_logit[users, items])
        r = np.clip(mean + rng.normal(0, self.cfg.noise, size=mean.shape), 0, 1)
        return users, items, r.astype(np.float32)


class SessionEnv:
    """Vectorized: runs B independent sessions in lockstep.

    The recommender sees, per session: the user id, its candidate set
    (fixed per session, chosen by the retriever), a mask of not-yet-shown
    candidates, and the history of shown items / observed rewards.
    """

    def __init__(self, world: World, candidates: np.ndarray, rng: np.random.Generator):
        self.w = world
        self.cfg = world.cfg
        self.cands_all = candidates      # [n_users, K] item ids
        self.rng = rng

    def reset(self, users: np.ndarray):
        cfg = self.cfg
        B = len(users)
        self.users = users
        self.cands = self.cands_all[users]                    # [B, K]
        self.mask = np.ones(self.cands.shape, dtype=bool)     # available
        self.boredom = np.zeros((B, cfg.n_cats), dtype=np.float32)
        self.sat = np.full(B, cfg.sat_init, dtype=np.float32)
        self.t = np.zeros(B, dtype=np.int64)
        self.done = np.zeros(B, dtype=bool)
        # observable history features
        self.hist = np.zeros((B, cfg.n_cats), dtype=np.float32)  # decayed category counts
        self.ema_r = np.full(B, 0.5, dtype=np.float32)
        self.last_r = np.zeros(B, dtype=np.float32)
        # bookkeeping
        self.ret = np.zeros(B, dtype=np.float64)
        self.length = np.zeros(B, dtype=np.int64)
        self.shown_cats = [[] for _ in range(B)]
        self.bait_count = np.zeros(B, dtype=np.int64)
        return self

    def expected_immediate(self):
        """True expected watch ratio of every candidate under the current
        hidden boredom state. [B, K]. Used only by the myopic oracle."""
        cat = self.w.item_cat[self.cands]
        bor = np.take_along_axis(self.boredom, cat, axis=1)
        L = self.w.base_logit[self.users[:, None], self.cands] - self.cfg.boredom_beta * bor
        return sigmoid(L)

    def step(self, action_idx: np.ndarray):
        """action_idx: [B] index into each session's candidate list.
        Sessions already done are ignored. Returns (reward, done)."""
        cfg = self.cfg
        B = len(self.users)
        alive = ~self.done
        ar = np.arange(B)
        item = self.cands[ar, action_idx]
        cat = self.w.item_cat[item]
        L = self.w.base_logit[self.users, item] - cfg.boredom_beta * self.boredom[ar, cat]
        r = np.clip(sigmoid(L) + self.rng.normal(0, cfg.noise, size=B), 0, 1).astype(np.float32)
        r = np.where(alive, r, 0.0).astype(np.float32)

        experienced = r - cfg.bait_harm * self.w.bait[item]
        self.sat = np.where(alive, (1 - cfg.sat_alpha) * self.sat + cfg.sat_alpha * experienced, self.sat)

        # dynamics
        self.boredom *= np.where(alive, cfg.boredom_decay, 1.0)[:, None]
        self.boredom[ar[alive], cat[alive]] += 1.0
        self.hist *= np.where(alive, cfg.boredom_decay, 1.0)[:, None]
        self.hist[ar[alive], cat[alive]] += 1.0
        self.mask[ar[alive], action_idx[alive]] = False
        self.ema_r = np.where(alive, 0.7 * self.ema_r + 0.3 * r, self.ema_r)
        self.last_r = np.where(alive, r, self.last_r)
        self.t += alive
        self.ret += r
        self.length += alive
        self.bait_count += (alive & (self.w.bait[item] > 0))
        for b in np.flatnonzero(alive):
            self.shown_cats[b].append(int(cat[b]))

        p_exit = sigmoid(cfg.exit_k * (cfg.exit_theta - self.sat))
        leave = self.rng.random(B) < p_exit
        newly_done = alive & (leave | (self.t >= cfg.horizon) | (~self.mask.any(axis=1)))
        self.done = self.done | newly_done
        return r, newly_done, alive

    def metrics(self):
        div = np.array([len(set(c)) / max(len(c), 1) for c in self.shown_cats])
        return {
            "session_return": self.ret.copy(),
            "session_length": self.length.astype(float),
            "per_step_reward": self.ret / np.maximum(self.length, 1),
            "category_diversity": div,
            "clickbait_share": self.bait_count / np.maximum(self.length, 1),
        }
