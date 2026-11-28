#!/bin/bash
# BASE-min with the tool cache (oe9W Q1: one-shot minimal-plan baseline with tool caching). Same order and settings as the other runs.
set -u
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
C=$REPO/benchmark/cods_track1
D=$REPO/rebuttal/scripts/runs   # make_order.py; run logs and runs_status.txt are written here
cd "$C"
T=BASE-min-cache-ds
ids=$(python3 "$D/make_order.py" "$T")
echo "$(date '+%F %T') launching $T (paid)" >> "$D/runs_status.txt"
env RUNNER=baseline RUN_TAG=$T BASE_MIN_PLAN=1 USE_TOOL_CACHE=1 UTTERANCE_IDS="$ids" KEEP_ID_ORDER=1 \
    TOKENROUTER_MODEL=deepseek/deepseek-v4.1-flash-1017 \
  docker compose -p rebuttal -f docker-compose.rebuttal.yml run --rm assetopsbench >> "$D/run_$T.log" 2>&1
echo "$(date '+%F %T') finished $T (exit $?)" >> "$D/runs_status.txt"
