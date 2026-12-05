# Session Value vs. Next Click

RL for long-horizon recommendation. CS 6001 Master's Project, Texas Tech University.
Author: Tafara Kasparov Mhangami.
Full report: [report.pdf](report.pdf)

A recommender that ranks by predicted watch ratio (the "next click") serves the
user's favourite category over and over and keeps serving engaging clickbait,
and the user leaves early. This repo builds a session-level user simulator on
real KuaiRec video categories and compares next-click ranking against a Double
DQN trained to maximize total watch over the session. The comparison is
controlled: the gamma=0 DQN is the same network trained on the same data with
no planning.

## Layout

```
lhrec/
  data.py        KuaiRec category loader (robust to the file's unquoted commas) + optional small_matrix loader
  env.py         World (users, items, affinities, clickbait) and vectorized SessionEnv (boredom, satisfaction, exit)
  models.py      MF retriever, observable features, baseline policies, Q-network
  dqn.py         Double DQN training loop (gamma=0 gives a learned myopic ranker)
  pipeline.py    build world -> logged data -> MF -> candidates -> splits; evaluation helpers
scripts/
  run_experiments.py   main experiment (3 gammas x 3 seeds) and clickbait-harm sweep
  analyze.py           reloads saved checkpoints, re-evaluates every policy, writes tables + survival curves
  reproduce_all.sh     runs everything from scratch, then compare_to_reference.py
  compare_to_reference.py  checks fresh results against results/reference/
  paired_stats.py      user-level paired comparisons with bootstrap CIs
  ceiling_check.py     diagnostic reference: oracle that never shows clickbait
  make_figures.py      figures/*.png
  sanity_checks.py     simulator and feature invariants
data/kuairec_caption_category.csv   from the KuaiRec GitHub repo (CC BY-SA 4.0)
results/  figures/
```

## Reproduce everything and check it against the report

```bash
pip install -r requirements.txt
bash scripts/reproduce_all.sh
```

This retrains every model from scratch (about 2 hours on a 2-core CPU), regenerates
all tables and figures, and then runs `scripts/compare_to_reference.py`, which
compares the fresh numbers with the ones reported in `report.pdf` (frozen in
`results/reference/`). Retraining is seeded but not bit-identical across machines,
so the checker allows small differences in session return and requires the policy
ranking and the sign of every paired comparison to match.

To check only the evaluation (minutes, no retraining), run
`python scripts/analyze.py` and compare its table with Section 7 of the report.

## Reproduce (CPU only, about 1.5 hours on 2 cores)

```bash
pip install -r requirements.txt
python scripts/sanity_checks.py
python scripts/run_experiments.py main  --steps 400000            # ~50 min
python scripts/run_experiments.py sweep --steps 250000 --gammas 0 0.9   # ~25 min
python scripts/analyze.py
python scripts/make_figures.py
```

Quick smoke test: `python scripts/run_experiments.py main --steps 8000 --seeds 0 --gammas 0 0.9`.

## Running on the real KuaiRec matrix

The report includes both runs (Section 7 synthetic, Section 7.1 real). The
KuaiRec archive (432 MB) is not included in this zip; to reproduce the real run:

```bash
cd data
wget https://zenodo.org/records/18164998/files/KuaiRec.zip && unzip KuaiRec.zip
cd ..
python scripts/run_experiments.py main --mode kuairec --steps 400000
python scripts/analyze.py --mode kuairec
python scripts/paired_stats.py --mode kuairec
```

In `kuairec` mode each user's base engagement with each video is the real
small-matrix watch ratio (1,411 users x 3,327 videos); boredom, clickbait and
the exit model are applied on top. Clickbait flags are still assigned at random
(10% of videos), because KuaiRec has no clickbait label.
