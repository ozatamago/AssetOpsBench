# Experimental results (CODS Track 1, `track1_result`)

This folder holds every result in `benchmark/cods_track1/track1_result/` from the authors' machine, packed with `tar` + `xz`.
The unpacked size is about 7 GB (15,780 files). The packed size is in `MANIFEST.sha256`.

The results support the failure mode analysis (FMA) paper:
"What Existing Failure Mode Analysis Misses" (NeurIPS 2026 E&D, submission 3660)
and its revision "More Failure Flags, No Better Outcomes" (ARR October 2026, submission 4407).
The folder also holds the runs of other experiments in the same benchmark (SPIN, RAX, RAFA, allocation-only and annotated-only planners).

## Unpack

Each archive holds one folder, with its path inside `track1_result/`.
Archives larger than 99 MB are split into `*.tar.xz.part-aa`, `*.part-ab`, ... (GitHub limits a file to 100 MB).

```bash
cd results/track1_result
sha256sum -c ../MANIFEST.sha256          # macOS: shasum -a 256 -c ../MANIFEST.sha256
mkdir -p ../../benchmark/cods_track1/track1_result
for f in *.tar.xz; do tar -xJf "$f" -C ../../benchmark/cods_track1/track1_result; done
for p in $(ls *.part-aa | sed 's/\.part-aa$//'); do cat "$p".part-* | tar -xJf - -C ../../benchmark/cods_track1/track1_result; done
```

Paths inside the JSON files start with `/home/track1_result/`. This is the mount point in the Docker container (`benchmark/cods_track1/docker-compose.yml`).

## Archive names

`<folder>__<run>.tar.xz`. A run name `[ReAct_CD][no_verify]Model_16` becomes `ReAct_CD_no_verify_Model_16`.
`Model_16` and `Model_20` are model ids of the AssetOpsBench harness.

| Archive prefix | Content |
|---|---|
| `plan__*` | Plans made by the planner, one folder per condition |
| `trajectory__*` | Execution trajectories, one JSON per scenario (`Q_<id>_trajectory.json`) |
| `trajefm_outputs_new__fma_cache__*` | Stage-level FMA judge outputs: `stage1_node_fma` ... `stage7_recovery_execution`, `verification_only` |
| `trajefm_outputs_new__fma_report__*` | Stage-level FMA flags per trajectory (`fma_flags_Q<id>.json`) |
| `trajfm_outputs` | Run-level (existing) FMA outputs and their CSV summaries |
| `node_signature_table`, `frequency_model` | Node signatures and node-type risk (`frequency_model_with_risk.json`) |
| `verifier_oracle` | Verification oracle: threshold sweep and rows with assigned risk |
| `verification_f1`, `verification_oracle` | Planner-versus-oracle placement scores and verifier caches |
| `exception_reason_taxonomy`, `plan_taxonomy` | Taxonomies used for node signatures |
| `recovery_only`, `analysis`, `eval`, `exp`, `tables` | Recovery-only runs, outcome lift, evaluation outputs, other tables |

## Where the paper's numbers come from

The three FMA conditions are `[ReAct_CD]Model_16` (BASE), `[ReAct_CD][no_verify]Model_16` (NoVerify) and `[ReAct_CD][oracle_verify_recovery]Model_16` (OracleVerify+Recovery).

| Result in the paper | Files |
|---|---|
| 111 analyzed trajectories (NeurIPS Table 4; ARR staged set) | `trajefm_outputs_new__fma_report__ReAct_CD_oracle_verify_recovery_Model_16` (111 `fma_flags_Q*.json`, 1,512 flags) |
| Stage-level judge outputs behind those flags | `trajefm_outputs_new__fma_cache__ReAct_CD_oracle_verify_recovery_Model_16` |
| Trajectories of the three conditions | `trajectory__ReAct_CD_Model_16`, `trajectory__ReAct_CD_no_verify_Model_16`, `trajectory__ReAct_CD_oracle_verify_recovery_Model_16` |
| Node signatures and risk (Sec. 4.1) | `node_signature_table`, `frequency_model` (`[ReAct_CD][no_verify]Model_16/frequency_model_with_risk.json`) |
| Oracle threshold, tau = 0.6603 (NeurIPS Fig. 4) | `verifier_oracle` (`[ReAct_CD][no_verify]Model_16_resweep/threshold_sweep_curve.csv`) |
| Planner versus oracle placement (NeurIPS Table 3) | `verification_f1` (which run gives Table 3 is not yet confirmed) |
| Run-level (existing) FMA outputs | `trajfm_outputs` |

The scripts that produce these files are in this branch: `src/TrajFM_vr/failure_mode_analysis.py`, `build_new_fma_row.py`, `src/agent_hive/workflows/verifier_oracle_threshold_sweep.py`, `src/agent_hive/workflows/verification_f1_score.py`, `planner_verification_f1.py` and `plot_fma_cache_stage_decomposition.py`.
