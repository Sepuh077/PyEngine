#!/usr/bin/env bash
# Compare engine frame times of the working tree against a git revision.
#
#   benchmarks/compare_baseline.sh [BASE_REF]
#
# BASE_REF defaults to HEAD when engine/ has uncommitted changes, and to
# HEAD~1 when it has none. The baseline is exported to a temporary folder,
# so the working tree and the stash list are never touched.
#
# Environment: PY (interpreter), COUNTS (object counts), FRAMES (frames per run).
set -euo pipefail
cd "$(dirname "$0")/.."

find_python() {
  local c
  if [ -n "${PY:-}" ]; then echo "$PY"; return; fi
  if [ -n "${VIRTUAL_ENV:-}" ]; then
    for c in "$VIRTUAL_ENV/bin/python" "$VIRTUAL_ENV/Scripts/python.exe"; do
      if [ -x "$c" ]; then echo "$c"; return; fi
    done
  fi
  for c in .venv/bin/python venv/bin/python .venv/Scripts/python.exe venv/Scripts/python.exe; do
    if [ -x "$c" ]; then echo "$PWD/$c"; return; fi
  done
  for c in python3 python; do
    if command -v "$c" >/dev/null 2>&1; then echo "$c"; return; fi
  done
  echo "No Python found. Set PY to an interpreter." >&2
  return 1
}
PY=$(find_python)
COUNTS="${COUNTS:-100 500 1000 2000}"
FRAMES="${FRAMES:-40}"

BASE="${1:-}"
if [ -z "$BASE" ]; then
  if [ -n "$(git status --porcelain -- engine)" ]; then BASE=HEAD; else BASE=HEAD~1; fi
fi
if ! git rev-parse --verify -q "$BASE^{commit}" >/dev/null; then
  echo "Unknown revision '$BASE'. Usage: $0 [BASE_REF]" >&2
  exit 2
fi

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
git archive "$BASE" engine | tar -x -C "$TMP"
# Same benchmark code on both sides.
mkdir "$TMP/tests"
cp tests/__init__.py tests/window_support.py "$TMP/tests/"
mkdir "$TMP/benchmarks"
cp benchmarks/bench_frame.py benchmarks/bench_update.py "$TMP/benchmarks/"
# Reuse the compiled extensions for modules whose source did not change.
for so in engine/cython/*.so engine/cython/*.pyd; do
  [ -e "$so" ] || continue
  name=$(basename "$so")
  src="engine/cython/${name%%.*}.pyx"
  if cmp -s "$src" "$TMP/$src"; then cp "$so" "$TMP/$so"; fi
done

fps() {
  local dir=$1 out; shift
  if ! out=$(cd "$dir" && PYGAME_HIDE_SUPPORT_PROMPT=1 "$PY" "$@" 2>"$TMP/err.log"); then
    cat "$TMP/err.log" >&2
    echo "Benchmark failed: $*" >&2
    return 1
  fi
  echo "$out" | sed -n 's/.*TOTAL.*(\(.*\)FPS.*/\1/p' | tr -d ' '
}

run_all() {
  local dir=$1 n s m
  for n in $COUNTS; do
    s=$(fps "$dir" benchmarks/bench_frame.py "$n" "$FRAMES" shared on)
    m=$(fps "$dir" benchmarks/bench_update.py "$n" "$FRAMES")
    echo "  n=$n static=${s}fps moving=${m}fps"
  done
}

echo "=== BASELINE ($BASE $(git rev-parse --short "$BASE")) ==="
run_all "$TMP"
echo "=== WORKING TREE ==="
run_all "$PWD"
