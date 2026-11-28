#!/bin/bash
# Second runs of BASE-ds and SPIN-ds (oe9W W3: run-to-run variation), same settings and order as the first runs.
set -u
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
C=$REPO/benchmark/cods_track1
D=$REPO/rebuttal/scripts/runs   # make_order.py; run logs and runs_status.txt are written here
cd "$C"
run() {  # tag runner
  local ids; ids=$(python3 "$D/make_order.py" "$1")
  if [ -z "$ids" ]; then echo "$(date '+%F %T') $1 already complete" >> "$D/runs_status.txt"; return; fi
  env RUNNER=$2 RUN_TAG=$1 UTTERANCE_IDS="$ids" KEEP_ID_ORDER=1 \
      TOKENROUTER_MODEL=deepseek/deepseek-v4.1-flash-1017 \
    docker compose -p rebuttal -f docker-compose.rebuttal.yml run --rm assetopsbench >> "$D/run_$1.log" 2>&1
  echo "$(date '+%F %T') finished $1 (exit $?)" >> "$D/runs_status.txt"
}
echo "$(date '+%F %T') launching second BASE and SPIN runs (paid)" >> "$D/runs_status.txt"
run BASE-ds-r2 baseline & sleep 15
run SPIN-ds-r2 spin &
wait
echo "$(date '+%F %T') both second runs finished" >> "$D/runs_status.txt"
