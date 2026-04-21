#!/usr/bin/env bash
# N2 (bandwidth-sensitive regime): paired Lx vs LinUCB under background load.
#
# You must apply WAN rate-limit + optional RTT *before* this script, on the path
# to your API host (see experiments/n2_tc_netem_linux.sh on Linux, or macOS
# Network Link Conditioner / router QoS / phone hotspot).
#
# Usage (from repo root):
#   chmod +x experiments/run_n2_collect.sh
#   ./experiments/run_n2_collect.sh
#
# Env overrides:
#   STRESS_WORKERS=3 WARMUP_S=45 PER_CATEGORY=4 OUT_PREFIX=results/N2_run1 ./experiments/run_n2_collect.sh

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

STRESS_WORKERS="${STRESS_WORKERS:-3}"
WARMUP_S="${WARMUP_S:-45}"
PER_CATEGORY="${PER_CATEGORY:-4}"
OUT_PREFIX="${OUT_PREFIX:-results/N2_bandwidth_limited_ab}"

echo "=== N2 collect: Lx then LinUCB ==="
echo "  repo: $ROOT"
echo "  stress_workers=$STRESS_WORKERS  warmup_s=$WARMUP_S  per_category=$PER_CATEGORY"
echo "  out_prefix=$OUT_PREFIX"
echo "  (Ensure rate-limit/RTT is active toward your server_base_url in local/config.py)"
echo ""

exec python -u -m local.collect_mtbench_linucb_stress \
  --stress-workers "$STRESS_WORKERS" \
  --stress-warmup-s "$WARMUP_S" \
  --per-category "$PER_CATEGORY" \
  --quiet \
  --out-prefix "$OUT_PREFIX" \
  -- "$@"
