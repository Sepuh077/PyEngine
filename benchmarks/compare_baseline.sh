#!/usr/bin/env bash
# Compare engine frame times against the pre-optimization commit.
# Stashes local changes, measures, restores, measures again.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
COUNTS="${COUNTS:-100 500 1000 2000}"
run_all() {
  for n in $COUNTS; do
    s=$($PY benchmarks/bench_frame.py  "$n" 40 shared on 2>/dev/null | grep TOTAL | sed 's/.*(\(.*\)FPS.*/\1/' | tr -d ' ')
    m=$($PY benchmarks/bench_update.py "$n" 40        2>/dev/null | grep TOTAL | sed 's/.*(\(.*\)FPS.*/\1/' | tr -d ' ')
    echo "  n=$n static=${s}fps moving=${m}fps"
  done
}
echo "=== BASELINE (stashed) ==="
git stash -q -u -- engine
run_all
git stash pop -q
echo "=== OPTIMIZED ==="
run_all
