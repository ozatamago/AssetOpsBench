# Protocol: human validation of the staged FMA labels (for the authors, not for annotators)

## Data
- Condition `[ReAct_CD][oracle_verify_recovery]Model_16`: 111 trajectories, 1,512 LLM flags (judge: gpt-oss-120b).
- `scripts/sample_items.py` (seed 20261223) draws the items. Its first-break rule reproduces Table 4 of the NeurIPS version (node_fma 106, verifier_miss 1, diagnosis_to_recovery 2, none 2; S1 69, S2 30, S3 7).

## Samples
| Set | Items | How drawn |
|---|---|---|
| H1 | 40 trajectories | All 5 trajectories whose LLM first break is not node_fma, plus 35 node_fma trajectories stratified by node (S1 23, S2 10, S3 2) |
| H2 | 70 flags (from 44 trajectories) | 10 per stage, simple random sample within the stage |
| Pilot | 5 trajectories, 7 flags | Trajectories outside H1; one flag per stage, from trajectories outside H1 |

## Two LLM rules for the first break (both compared with the human reference)
- **Paper rule** (`build_new_fma_row.py`): the first stage, in the fixed stage order, that has any flag. A node_fma flag at S3 therefore beats a handoff flag at S2. Under this rule, "95.5% of first breaks are at node_fma" means the share of trajectories that have any node_fma flag. It does not show which failure came first in time.
- **Chronological rule:** the earliest flagged node in execution order. Within one node, the stage order follows the guideline. The two rules disagree on 16 of 111 trajectories.

## Analysis (`scripts/score.py`)
- **Human vs human** (sheets as first submitted):
  - H1 stage, node and mode: raw agreement and Cohen's κ, with 95% bootstrap CIs over trajectories.
  - H1 step (source nodes only): exact and ±1 agreement, with the number of items.
  - H2 `occurred` and `best_mode`: the same statistics.
- **LLM vs the adjudicated reference:**
  - H1, for both rules: agreement on stage, node and mode.
  - H1: a weighted population estimate of "first break at node_fma", to compare with 95.5%. Each item is weighted by its stratum.
  - H2: precision per stage (Wilson CIs) and exact-mode agreement.
  - H2 overall precision with a cluster bootstrap over trajectories, plus bounds that treat every `cannot_tell` as no or as yes.
- `cannot_tell`, `CANNOT_TELL` and `unresolved` are excluded from agreement, κ and precision; their counts are reported.
- The H2 workbook is given only after both H1 sheets are locked (14 H2 trajectories are also H1 trajectories).
- **Not measured:** recall. H2 samples flags only. H3, a blind node × stage annotation of 15 trajectories, would measure recall.

## Literature basis
| Practice | Source |
|---|---|
| Earliest-error index or "none" | ProcessBench (ACL 2025) |
| Confident/uncertain flag; consensus adjudication without voting | Who&When (ICML 2025) |
| Neutral label; screening with gold items | PRM800K (Lightman et al.) |
| Calibration rounds before the final labeling; human κ 0.79–0.88 | MAST (NeurIPS 2025 D&B) |
| Uncertain flag; precision as the main metric for judges | AgentRewardBench (COLM 2025) |
| Criteria drift: run a pilot, then freeze the guideline | EvalGen (UIST 2024) |
| Report % agreement together with a chance-corrected statistic | Judging the Judges (arXiv 2406.12624) |
| Same instructions for humans and the LLM | Chiang & Lee (ACL 2023) |
| Full instructions, annotator information, pay, consent, ethics review, AI use | ARR Responsible NLP checklist D1–D5 and E1 |

The first break is defined descriptively (the first point where the trajectory goes wrong), not counterfactually as in Who&When. A counterfactual judgment ("would fixing this step change the outcome?") cannot be made from the logs.

## For the paper and the ARR checklist
- The annotators are authors. Disclose this and their expertise. State pay (D2) and ethics review (D4); both are still to be decided.
- Put GUIDELINE.md v1.0 in the appendix, with a screenshot of the viewer (D1).
- Report the time per item from the `minutes` column.

## Time (from the review by Astra 6.3; check it against the pilot)
- H2 was reduced from 140 to 70 flags (10 per stage) on 2026-12-23, because Astra 6.3 estimated 340–480 minutes per annotator for the main labeling with 140 flags.
- Rough estimate with 70 flags: H1 about 200 minutes (5 per trajectory) and H2 about 105–140 minutes (1.5–2 per flag), so about 5–6 hours, before the pilot and adjudication. Check it against the pilot.
- With 10 flags per stage, a stage's precision has a wide Wilson interval (for example 8/10 gives about [0.49, 0.94]). Report precision per stage, together with the pooled precision with the cluster bootstrap.
