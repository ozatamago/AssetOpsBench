#!/bin/bash
# Launch (or resume) the six rebuttal runs in parallel on DeepSeek via TokenRouter.
# Each run gets the scenarios it has not finished yet, in the shared order from make_order.py
# (categories interleaved, random within category), so partial results cover every category.
#   BASE-ds          baseline, paper configuration                    (reference)
#   SPIN-ds          SPIN, paper configuration                         (reference)
#   BASE-ctx-ds      baseline with context sharing                     PP1B W2, eZGk W2/W4, oe9W W4
#   SPIN-ctx-ds      SPIN with context sharing                         PP1B W2, eZGk W2/W4, oe9W W4
#   BASE-min-ds      one-shot minimal-plan baseline                    eZGk W1, oe9W W1
#   BASE-min-ctx-ds  one-shot minimal plan with context sharing        oe9W C1
# All runs use the corrected logger (LOGGER_FIX=1). TOKENROUTER_MODEL can be overridden.
set -u
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
C=$REPO/benchmark/cods_track1
D=$REPO/rebuttal/scripts/runs   # make_order.py; run logs and runs_status.txt are written here
cd "$C"
run() {  # tag runner ctx min [cache]
  local ids; ids=$(python3 "$D/make_order.py" "$1")
  if [ -z "$ids" ]; then echo "$(date '+%F %T') $1 already complete" >> "$D/runs_status.txt"; return; fi
  RUNNER=$2 RUN_TAG=$1 USE_DEP_CONTEXT=$3 BASE_MIN_PLAN=$4 USE_TOOL_CACHE=${5:-0} UTTERANCE_IDS="$ids" KEEP_ID_ORDER=1 \
    docker compose -p rebuttal -f docker-compose.rebuttal.yml run --rm assetopsbench >> "$D/run_$1.log" 2>&1
  echo "$(date '+%F %T') finished $1 (exit $?)" >> "$D/runs_status.txt"
}
echo "$(date '+%F %T') launching six runs (model ${TOKENROUTER_MODEL:-deepseek/deepseek-v4.1-flash-1017-free})" >> "$D/runs_status.txt"
run BASE-ds         baseline 0 0 & sleep 15
run SPIN-ds         spin     0 0 & sleep 15
run BASE-ctx-ds     baseline 1 0 & sleep 15
run SPIN-ctx-ds     spin     1 0 & sleep 15
run BASE-min-ds     baseline 0 1 & sleep 15
run BASE-min-ctx-ds baseline 1 1 & sleep 15
run BASE-cache-ds   baseline 0 0 1 &   # caching baseline (eZGk W4, oe9W C1), added 2026-11-26
wait
echo "$(date '+%F %T') all six finished" >> "$D/runs_status.txt"
