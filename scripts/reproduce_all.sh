#!/usr/bin/env bash
# Reproduce every result in the report from scratch, then compare with the
# reported numbers (results/reference/). About 2 hours on a 2-core CPU.
#
#   bash scripts/reproduce_all.sh            # synthetic + sweep (+ KuaiRec if the data is present)
#
# The real-data part needs the KuaiRec archive unzipped under data/
# (see README); without it that part is skipped.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== sanity checks"; python scripts/sanity_checks.py
echo "== main experiment, synthetic users"; python scripts/run_experiments.py main --steps 400000
echo "== clickbait-harm sweep"; python scripts/run_experiments.py sweep --steps 250000 --gammas 0 0.9
echo "== analysis"; python scripts/analyze.py; python scripts/paired_stats.py

if [ -f "data/KuaiRec 2.0/data/small_matrix.csv" ] || [ -f "data/KuaiRec/data/small_matrix.csv" ]; then
  echo "== main experiment, real KuaiRec"; python scripts/run_experiments.py main --mode kuairec --steps 400000
  python scripts/analyze.py --mode kuairec; python scripts/paired_stats.py --mode kuairec
else
  echo "== KuaiRec data not found under data/, skipping the real-data run"
fi

python scripts/make_figures.py
echo "== comparison with the report"; python scripts/compare_to_reference.py
