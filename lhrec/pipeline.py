"""Glue: build the world, logged data, retriever and featurizer; evaluate policies."""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from .data import build_catalog, load_kuairec_matrix, kuairec_matrix_path
from .env import SimConfig, World, SessionEnv
from .models import train_mf, retrieve_candidates, Featurizer

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


@dataclass
class Setup:
    cfg: SimConfig
    world: World
    mf: object
    mf_rmse: float
    cands: np.ndarray
    feat: Featurizer
    item_pop: np.ndarray
    train_users: np.ndarray
    val_users: np.ndarray
    test_users: np.ndarray
    cat_names: list


def build(cfg: SimConfig, data_dir: str = DATA_DIR) -> Setup:
    rng = np.random.default_rng(cfg.seed)
    cat_path = os.path.join(data_dir, "kuairec_caption_category.csv")
    W = None
    if cfg.mode == "kuairec":
        mpath = kuairec_matrix_path(data_dir)
        if mpath is None:
            raise FileNotFoundError("small_matrix.csv not found under data/; see README")
        from .data import load_kuairec_categories, CATEGORY_EN
        users, vids, W = load_kuairec_matrix(mpath)
        vid2cat = load_kuairec_categories(cat_path)
        from collections import Counter
        counts = Counter(vid2cat.get(int(v), "34") for v in vids)
        top = [c for c, _ in counts.most_common() if c != "34"][: cfg.n_cats - 1]
        cidx = {c: i for i, c in enumerate(top)}
        item_cat = np.array([cidx.get(vid2cat.get(int(v), "34"), cfg.n_cats - 1) for v in vids])
        cat_names = [CATEGORY_EN.get(c, c) for c in top] + ["Other"]
    else:
        _, item_cat, cat_names = build_catalog(cat_path, cfg.n_items, cfg.n_cats, rng)
    world = World(cfg, item_cat, W)

    lu, li, lr = world.logged_dataset(rng)
    mf, rmse = train_mf(lu, li, lr, world.n_users, world.n_items, seed=cfg.seed)
    cands = retrieve_candidates(mf, min(cfg.n_candidates, world.n_items))
    pop = np.bincount(li, weights=lr, minlength=world.n_items) / np.maximum(np.bincount(li, minlength=world.n_items), 1)
    feat = Featurizer(mf, world.item_cat, cfg.n_cats, cfg.horizon)
    perm = rng.permutation(world.n_users)
    n_test = max(1, int(0.2 * world.n_users))
    n_val = max(1, int(0.1 * world.n_users))
    return Setup(cfg, world, mf, rmse, cands, feat, pop.astype(np.float32),
                 np.sort(perm[n_test + n_val:]), np.sort(perm[n_test:n_test + n_val]),
                 np.sort(perm[:n_test]), cat_names)


def run_sessions(setup: Setup, policy, users: np.ndarray, rng: np.random.Generator):
    env = SessionEnv(setup.world, setup.cands, rng).reset(users)
    while not env.done.all():
        a = policy.act(env)
        env.step(a)
    return env.metrics()


def evaluate(setup: Setup, policy, users=None, reps: int = 5, seed: int = 123):
    """Average metrics over `reps` sessions for each user."""
    users = setup.test_users if users is None else users
    rng = np.random.default_rng(seed)
    allm = [run_sessions(setup, policy, users, rng) for _ in range(reps)]
    return {k: np.concatenate([m[k] for m in allm]) for k in allm[0]}


def summarize(m):
    return {k: (float(np.mean(v)), float(np.std(v) / np.sqrt(len(v)))) for k, v in m.items()}
