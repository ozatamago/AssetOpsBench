#!/bin/bash
# The judge calls behind rebuttal/results/judge/*.jsonl (evaluation_agent prompt of ReActXen, gpt-5-mini via TokenRouter,
# reasoning effort low, every step output passed in full). Paid API calls; the saved outputs are what the tables use.
# Needs: TOKENROUTER_API_KEY in the environment, and REACTXEN_ROOT pointing to a clone of https://github.com/IBM/ReActXen.
# Item order is shuffled with --seed; each output file can be resumed (items already judged are skipped).
set -u
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
J=$REPO/rebuttal/results/judge
RUNS=$REPO/rebuttal/results/runs
cd "$(dirname "$0")"
judge() { python3 judge_tokenrouter.py --judge evalagent --model openai/gpt-5-mini --reasoning-effort low --workers 6 "$@"; }

# Pass 1. Paper runs (Llama-4-Maverick, saved in benchmark/cods_track1/track1_result) and DeepSeek run 1.
judge --systems BASE,SPIN-a                 --out $J/judge_gpt5mini_evalagent_paper.jsonl
judge --systems SPIN-Sim,SPIN-Critic        --out $J/judge_gpt5mini_evalagent_paper_ablations.jsonl
judge --results-root $RUNS --systems BASE-ds,SPIN-ds   --out $J/judge_gpt5mini_evalagent_rebuttal.jsonl
judge --results-root $RUNS --systems BASE-ds-r2        --out $J/judge_gpt5mini_evalagent_r2.jsonl
judge --results-root $RUNS --systems SPIN-ds-r2        --out $J/judge_gpt5mini_evalagent_r2.jsonl
judge --results-root $RUNS --systems SPIN-notrunc-ds   --out $J/judge_gpt5mini_evalagent_notrunc.jsonl

# Passes 2 and 3 (judge stability): same settings, only the item order differs.
for p in 2 3; do
  judge --seed 2026112$p --systems BASE,SPIN-a --out $J/judge_gpt5mini_evalagent_paper_pass$p.jsonl
  judge --seed 2026112$p --results-root $RUNS --systems BASE-ds,SPIN-ds --out $J/judge_gpt5mini_evalagent_rebuttal_pass$p.jsonl
done
