#!/bin/bash
# Entrypoint for the rebuttal runs (ARR Oct 2026 #4361). Used by docker-compose.rebuttal.yml.
#   RUNNER         spin | baseline
#   RUN_TAG        output folder tag, e.g. SPIN-ds, BASE-ds, BASE-min-ds (never "SPIN" or "BASE")
#   UTTERANCE_IDS  comma-separated scenario IDs; empty = all 141
#   LLM_BACKEND    tokenrouter (default) routes every LLM call to TOKENROUTER_MODEL
#   EMBED_BACKEND  local (default) uses overrides/local_embedder.py instead of watsonx
#   LOGGER_FIX, USE_DEP_CONTEXT, BASE_MIN_PLAN  see the runners and workflows
set -euo pipefail

: "${RUNNER:?RUNNER must be spin or baseline}"
: "${RUN_TAG:?RUN_TAG must be set}"
case "$RUN_TAG" in SPIN|BASE) echo "RUN_TAG=$RUN_TAG would mix with the paper's folders; use another tag" >&2; exit 1;; esac

source /opt/conda/etc/profile.d/conda.sh
conda activate assetopsbench
SP=/opt/conda/envs/assetopsbench/lib/python3.12/site-packages

# 1) Same ReActXen patch as the paper's entrypoints (commit 97606e8).
PATCH_BASE="https://raw.githubusercontent.com/IBM/ReActXen/97606e87e0ee94e6c23af72fbf55e26246aae200/src/reactxen"
curl -fsSL "$PATCH_BASE/utils/model_inference.py" -o "$SP/reactxen/utils/model_inference.py"
curl -fsSL "$PATCH_BASE/agents/react/agents.py" -o "$SP/reactxen/agents/react/agents.py"
echo "[rebuttal] applied ReActXen 97606e8 patch"

# 2) TokenRouter override appended after the patch.
if [ "${LLM_BACKEND:-tokenrouter}" = "tokenrouter" ]; then
  export LLM_BACKEND=tokenrouter
  cat /home/overrides/tokenrouter_override.py >> "$SP/reactxen/utils/model_inference.py"
  echo "[rebuttal] LLM calls -> TokenRouter model ${TOKENROUTER_MODEL:-deepseek/deepseek-v4.1-flash-1017-free}"
fi
export EMBED_BACKEND="${EMBED_BACKEND:-local}"

# 3) Workflow for this runner.
if [ "$RUNNER" = "spin" ]; then
  cp /home/src_wf/track1_planning_spin.py "$SP/agent_hive/workflows/track1_planning.py"
  cp /home/run_track_1_spin.py /home/run_track_1.py
elif [ "$RUNNER" = "baseline" ]; then
  cp /home/src_wf/track1_planning_baseline.py "$SP/agent_hive/workflows/track1_planning.py"
  cp /home/run_track_1_baseline.py /home/run_track_1.py
else
  echo "RUNNER must be spin or baseline" >&2; exit 1
fi

python -m pip install -qU "psycopg[binary]>=3.1" "ibm-watsonx-ai>=1.4.0" 2>/dev/null || true

# 4) Scenario IDs.
if [ -z "${UTTERANCE_IDS:-}" ]; then
  UTTERANCE_IDS="$(python -c 'import json;print(",".join(str(json.loads(l)["id"]) for l in open("/home/scenarios/all_utterance.jsonl") if l.strip()))')"
fi

mkdir -p /home/track1_result/llm_calls
export LLM_CALL_LOG="/home/track1_result/llm_calls/${RUN_TAG}.jsonl"
echo "[rebuttal] RUNNER=$RUNNER RUN_TAG=$RUN_TAG LOGGER_FIX=${LOGGER_FIX:-0} USE_DEP_CONTEXT=${USE_DEP_CONTEXT:-0} BASE_MIN_PLAN=${BASE_MIN_PLAN:-0} SPIN_NO_MIN_RULE=${SPIN_NO_MIN_RULE:-0} SPIN_NO_TRUNC=${SPIN_NO_TRUNC:-0} SPIN_NO_SIM=${SPIN_NO_SIM:-0} EMBED_BACKEND=$EMBED_BACKEND"
echo "[rebuttal] scenarios: $UTTERANCE_IDS"

cd /home
python /home/run_track_1.py --utterance_ids "$UTTERANCE_IDS" --llm_model 16 2>&1 | tee "/home/track1_result/llm_calls/${RUN_TAG}.stdout.log"
echo "[rebuttal] finished RUN_TAG=$RUN_TAG"
