#!/bin/bash
# Single-factor SPIN ablations for the rebuttal (eZGk W1, oe9W W2), on the paid DeepSeek model.
#   SPIN-nomin-ds    SPIN without the minimal-plan instructions in the repair prompt  (SPIN_NO_MIN_RULE=1)
#   SPIN-notrunc-ds  SPIN that executes the full accepted plan (no truncation)        (SPIN_NO_TRUNC=1)
#   SPIN-nosim-ds    SPIN without the simulator (plan-only critic, as the paper's SPIN-Sim) (SPIN_NO_SIM=1)
# Everything else equals SPIN-ds: same order (make_order.py), 1M-token cap, budget stop, fixed logger.
set -u
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
C=$REPO/benchmark/cods_track1
D=$REPO/rebuttal/scripts/runs   # make_order.py; run logs and runs_status.txt are written here
cd "$C"
run() {  # tag switch
  local ids; ids=$(python3 "$D/make_order.py" "$1")
  if [ -z "$ids" ]; then echo "$(date '+%F %T') $1 already complete" >> "$D/runs_status.txt"; return; fi
  env RUNNER=spin RUN_TAG=$1 $2=1 UTTERANCE_IDS="$ids" KEEP_ID_ORDER=1 \
      TOKENROUTER_MODEL=deepseek/deepseek-v4.1-flash-1017 \
    docker compose -p rebuttal -f docker-compose.rebuttal.yml run --rm assetopsbench >> "$D/run_$1.log" 2>&1
  echo "$(date '+%F %T') finished $1 (exit $?)" >> "$D/runs_status.txt"
}
echo "$(date '+%F %T') launching three ablation runs (paid)" >> "$D/runs_status.txt"
run SPIN-nomin-ds   SPIN_NO_MIN_RULE & sleep 15
run SPIN-notrunc-ds SPIN_NO_TRUNC    & sleep 15
run SPIN-nosim-ds   SPIN_NO_SIM      &
wait
echo "$(date '+%F %T') all three ablation runs finished" >> "$D/runs_status.txt"
