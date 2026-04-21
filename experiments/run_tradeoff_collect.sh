#!/usr/bin/env bash
# Tradeoff collection: quality vs flow / tail latency for 4 policies.
#
# Usage:
#   chmod +x experiments/run_tradeoff_collect.sh
#   ./experiments/run_tradeoff_collect.sh
#
# Env overrides:
#   STRESS_WORKERS=3 WARMUP_S=45 PER_CATEGORY=3 REPEATS=5 \
#   OUT_PREFIX=results/mtbench_tradeoff_run1 ./experiments/run_tradeoff_collect.sh

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

STRESS_WORKERS="${STRESS_WORKERS:-0}"
WARMUP_S="${WARMUP_S:-20}"
PER_CATEGORY="${PER_CATEGORY:-3}"
REPEATS="${REPEATS:-3}"
POLICIES="${POLICIES:-Lx,L0,L1,LinUCB}"
OUT_PREFIX="${OUT_PREFIX:-results/mtbench_tradeoff}"

echo "=== Tradeoff collect: quality vs flow/tail ==="
echo "  repo: $ROOT"
echo "  stress_workers=$STRESS_WORKERS  warmup_s=$WARMUP_S"
echo "  per_category=$PER_CATEGORY repeats=$REPEATS policies=$POLICIES"
echo "  out_prefix=$OUT_PREFIX"
echo ""

exec python -u -m local.collect_mtbench_tradeoff \
  --stress-workers "$STRESS_WORKERS" \
  --stress-warmup-s "$WARMUP_S" \
  --per-category "$PER_CATEGORY" \
  --repeats "$REPEATS" \
  --policies "$POLICIES" \
  --quiet \
  --out-prefix "$OUT_PREFIX" \
  -- "$@"

