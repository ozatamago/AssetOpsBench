# Harness changes for the author-response runs

Every change is behind an environment variable that defaults to the paper's behaviour, so the paper's runs are unchanged.
`git diff a35545a -- <file>` shows each change.

| File | Change | Switch |
|---|---|---|
| `src/agent_hive/workflows/track1_planning_baseline.py` | Add SPIN's repair-prompt rule ("bare minimum number of tasks") to BASE's one-shot planner prompt | `BASE_MIN_PLAN=1` |
| same | Keep the planner's dependencies so each executor receives the outputs of earlier steps | `USE_DEP_CONTEXT=1` |
| `src/agent_hive/workflows/track1_planning_spin.py` | Context sharing, as above | `USE_DEP_CONTEXT=1` |
| same | Ablations: execute the whole accepted plan; drop the minimal-plan instruction; critic without simulator | `SPIN_NO_TRUNC=1`, `SPIN_NO_MIN_RULE=1`, `SPIN_NO_SIM=1` |
| `benchmark/cods_track1/run_track_1_baseline.py` | Tool cache: identical tool calls within a scenario reuse the stored result; hits and misses are logged | `USE_TOOL_CACHE=1` |
| `benchmark/cods_track1/run_track_1_spin.py` | Logger fix: plan-time tokens were added twice when summaries were not saved | `LOGGER_FIX=1` |
| both runners | Run tag, scenario order, and the budget stop file | `RUN_TAG`, `KEEP_ID_ORDER`, `TOKENROUTER_STOP_FILE` |
| `summarize.py`, `track1_planning_spin.py` | Optional local embedding model for the trajectory summaries and store queries | `EMBED_BACKEND=local` |
| `benchmark/cods_track1/docker-compose.rebuttal.yml`, `entrypoint_rebuttal.sh` (new) | Separate compose file: results go to `rebuttal/results/runs`, the rebuilt store is mounted, LLM calls go to TokenRouter | — |
| `benchmark/cods_track1/overrides/` (new) | TokenRouter client with per-call token logging, a per-scenario token cap, and a budget stop file; local embedder; store re-embedding | `LLM_CALL_LOG`, `TOKENROUTER_SCENARIO_CAP` |
