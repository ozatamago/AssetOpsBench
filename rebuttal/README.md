# Author-response experiments (ARR October 2026)

This folder holds the code, logs, and judge outputs behind every table in our author response.
Every number can be recomputed from the saved files below; no LLM or API call is needed for that.

## Recompute the tables (no API calls)

From the repository root:

```bash
tar -xJf rebuttal/results/runs/trajectory.tar.xz -C rebuttal/results/runs
python3 rebuttal/scripts/analysis/reproduce_tables.py            # all items, in the order of the response
python3 rebuttal/scripts/analysis/reproduce_tables.py PP1B-W2    # one item
python3 rebuttal/scripts/analysis/summarize_judge_passes.py      # judge stability (three passes)
python3 rebuttal/scripts/analysis/build_verdicts.py              # eZGk C1: critic verdicts of the paper's SPIN runs
python3 rebuttal/scripts/analysis/build_plan_tokens.py && python3 rebuttal/scripts/analysis/compare_bootstrap.py   # eZGk C2
```

Python 3.10+ with the standard library only; `reproduce_tables.py` imports the paper's metric functions from `make_table_2.py`.
Outputs of the last three commands are written to `rebuttal/results/derived/`.

| Response item | What | Command |
|---|---|---|
| General response | Judge stability over three passes | `summarize_judge_passes.py` |
| PP1B W1 | Re-judging; prefix truncation and correctness; outputs pointing to a file | `reproduce_tables.py PP1B-W1` |
| PP1B W2, eZGk W2 | Cost reduction on DeepSeek and with context sharing; length-matched self-review | `reproduce_tables.py PP1B-W2` |
| eZGk W1, oe9W W1, oe9W W2 | Minimal-plan baseline (BASE-min); one-component ablations | `reproduce_tables.py eZGk-W1` |
| eZGk W3 | All 141 vs the 98 held-out scenarios | `reproduce_tables.py eZGk-W3` |
| eZGk W4 | SPIN vs BASE with context sharing or a tool cache | `reproduce_tables.py eZGk-W4` |
| eZGk C1 | Critic verdicts and where they stop | `build_verdicts.py` |
| eZGk C2 | Plan-time tokens with the logger fix; logger check | `build_plan_tokens.py`, `compare_bootstrap.py`, `reproduce_tables.py eZGk-C1-C2` |
| oe9W W2 | Correctness of the paper's ablations | `reproduce_tables.py oe9W-W2` |
| oe9W W3 | Two runs of BASE and SPIN | `reproduce_tables.py oe9W-W3` |
| oe9W Q1 | SPIN vs BASE-min with context sharing or a tool cache | `reproduce_tables.py oe9W-Q1` |

Statistics: paired differences per scenario; 95% percentile bootstrap with scenarios as units (10,000 resamples, seed 20261125).
The held-out set is the 98 scenarios in neither the retrieval store (the 39 IDs on line 73 of `benchmark/cods_track1/entrypoint_spin.sh`) nor the prompt examples (scenarios 1–7).

## Contents

- `results/runs/`: the DeepSeek V4.1 Flash runs, one folder per system (`[<tag>]Model_16`), in the paper's format.
  - `exp/`, `plan/`: per-scenario summaries and plans.
  - `trajectory.tar.xz`: per-scenario trajectories (step outputs and self-review labels).
  - `llm_calls/`: token-cap events (`*.jsonl.events`), tool-cache events (`*.toolcache.jsonl`), and per-call token counts for the logger check (`SPIN-ds*.jsonl`).
- `results/judge/`: raw judge outputs (evaluation_agent prompt of ReActXen, gpt-5-mini, untruncated step outputs). One line per judged run.
- `scripts/runs/`: how the runs were launched (`launch_*.sh`, `make_order.py`) and how the retrieval store was rebuilt (`rebuild_store.sh`).
- `scripts/judge/`: the judge (`judge_tokenrouter.py`) and the calls behind `results/judge/` (`run_judges.sh`).
- `scripts/analysis/`: the scripts above.
- `harness_changes.md`: what we changed in the benchmark harness for these runs.

## Systems (tags)

| Tag | System | Harness switches |
|---|---|---|
| `BASE-ds`, `BASE-ds-r2` | BASE, runs 1 and 2 | `RUNNER=baseline` |
| `SPIN-ds`, `SPIN-ds-r2` | SPIN, runs 1 and 2 | `RUNNER=spin` |
| `BASE-min-ds` | BASE-min: BASE plus the one-line minimal-plan instruction | `BASE_MIN_PLAN=1` |
| `BASE-ctx-ds`, `SPIN-ctx-ds`, `BASE-min-ctx-ds` | with context sharing (each executor receives earlier step outputs) | `USE_DEP_CONTEXT=1` |
| `BASE-cache-ds`, `BASE-min-cache-ds` | with a tool cache (identical calls reuse results within a scenario) | `USE_TOOL_CACHE=1` |
| `SPIN-notrunc-ds` | SPIN without prefix truncation | `SPIN_NO_TRUNC=1` |
| `SPIN-nomin-ds` | SPIN without the minimal-plan instruction | `SPIN_NO_MIN_RULE=1` |
| `SPIN-nosim-ds` | SPIN without the simulator | `SPIN_NO_SIM=1` |
| `SPIN-ds-logger0` | SPIN with the original logger, scenarios 1–3 (logger check) | `LOGGER_FIX=0` |

All runs: every agent on DeepSeek V4.1 Flash (no reasoning) via TokenRouter, the 141 scenarios, the rebuilt store, the fixed logger, and a cap of 1M input tokens per scenario.

## Re-running (paid API calls)

Re-running the systems or the judge is not needed to recompute the tables. To do it anyway:
1. `bash rebuttal/scripts/runs/rebuild_store.sh` (needs Docker and the paper's `data_dump/aobdb.dump`).
2. Put `TOKENROUTER_API_KEY=...` in `benchmark/cods_track1/.env.local` (git-ignored), then run `rebuttal/scripts/runs/launch_*.sh`.
3. For the judge, set `TOKENROUTER_API_KEY` and `REACTXEN_ROOT` (a clone of https://github.com/IBM/ReActXen), then run `rebuttal/scripts/judge/run_judges.sh`.

LLM outputs vary between calls, so re-run values will differ slightly from the saved ones; the tables use the saved logs.
