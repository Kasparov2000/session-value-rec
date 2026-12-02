"""Data loading: KuaiRec video categories (always) and the KuaiRec
small_matrix (optional, used when present).

The caption/category CSV in the KuaiRec repo has unquoted commas inside
captions, so a naive CSV parse drops ~40% of rows. We parse each line from
both ends instead: video_id is the first field and the six category fields
are always the last six.
"""
from __future__ import annotations

import csv
import io
import os
from collections import Counter

import numpy as np

# English names for KuaiRec first-level categories (ids from the dataset).
CATEGORY_EN = {
    "28": "Local news", "8": "Looks", "34": "Other", "5": "Fashion",
    "33": "Selfie", "11": "Lifestyle", "12": "Food", "6": "Celebrity",
    "1": "Dance", "9": "Comedy", "7": "Sports", "25": "Parenting",
    "15": "Art", "13": "Rural life", "19": "Relationships", "20": "Anime",
    "17": "Pets", "26": "Photography", "2": "Music", "32": "Short drama",
    "18": "Cars", "10": "Travel", "3": "Gaming", "29": "Science & law",
    "16": "Health", "23": "Politics", "4": "Beauty", "35": "Military",
    "31": "Fitness", "36": "Home", "39": "Film & TV", "21": "Humanities",
    "27": "Tech", "14": "Education", "22": "Finance", "37": "Oddities",
    "38": "Books", "24": "Astrology",
}


def load_kuairec_categories(path: str) -> dict[int, str]:
    """Return {video_id: first_level_category_id} for every parseable row."""
    out: dict[int, str] = {}
    with open(path, encoding="utf-8") as f:
        text = f.read()
    # csv handles quoted multi-line fields; we then repair over-split rows.
    reader = csv.reader(io.StringIO(text))
    header = [h.strip() for h in next(reader)]
    n = len(header)
    for row in reader:
        if len(row) < n:
            continue
        try:
            vid = int(row[0].strip())
        except ValueError:
            continue
        tail = row[-6:]  # first/second/third level id + name
        cat = tail[0].strip()
        if cat in ("", "-124"):
            cat = "34"  # map unknown to "Other"
        out[vid] = cat
    return out


def build_catalog(cat_path: str, n_items: int, n_cats: int, rng: np.random.Generator):
    """Sample n_items real KuaiRec videos, keeping the real category mix.

    Categories outside the top (n_cats - 1) are merged into "Other".
    Returns (video_ids, item_cat [n_items] int, cat_names list).
    """
    vid2cat = load_kuairec_categories(cat_path)
    counts = Counter(vid2cat.values())
    top = [c for c, _ in counts.most_common() if c != "34"][: n_cats - 1]
    names = [CATEGORY_EN.get(c, c) for c in top] + ["Other"]
    cidx = {c: i for i, c in enumerate(top)}
    vids = np.array(sorted(vid2cat))
    chosen = rng.choice(vids, size=min(n_items, len(vids)), replace=False)
    item_cat = np.array([cidx.get(vid2cat[v], n_cats - 1) for v in chosen])
    return chosen, item_cat, names


def load_kuairec_matrix(path: str, video_ids: np.ndarray | None = None):
    """Load KuaiRec small_matrix.csv into a dense user x item watch_ratio array.

    Returns (user_ids, video_ids, W) where W[u, i] is watch_ratio (NaN if
    missing). If video_ids is given, columns follow that order and videos not
    in the matrix are dropped by the caller.
    """
    import pandas as pd

    df = pd.read_csv(path, usecols=["user_id", "video_id", "watch_ratio"])
    df = df.groupby(["user_id", "video_id"], as_index=False)["watch_ratio"].mean()
    users = np.sort(df.user_id.unique())
    vids = np.sort(df.video_id.unique()) if video_ids is None else np.asarray(video_ids)
    uix = {u: k for k, u in enumerate(users)}
    vix = {v: k for k, v in enumerate(vids)}
    W = np.full((len(users), len(vids)), np.nan, dtype=np.float32)
    keep = df.video_id.isin(vix)
    d = df[keep]
    W[d.user_id.map(uix).values, d.video_id.map(vix).values] = d.watch_ratio.values
    return users, vids, W


def kuairec_matrix_path(data_dir: str) -> str | None:
    for p in ("KuaiRec 2.0/data/small_matrix.csv", "KuaiRec/data/small_matrix.csv",
              "small_matrix.csv"):
        full = os.path.join(data_dir, p)
        if os.path.exists(full):
            return full
    return None
