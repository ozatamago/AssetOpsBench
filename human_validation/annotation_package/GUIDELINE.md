# Annotation guideline: human validation of staged FMA labels (v0.5, before the pilot)

## 0. Column index

Use this index while you fill a sheet. Fill only the yellow cells; use the drop-down list where the cell has one. The rules for each column are in the section given here.

| Sheet | Column | What to enter | Section |
|---|---|---|---|
| H1 | `first_break_node` | The node of the first break, NONE, or CANNOT_TELL | 4 |
| H1 | `first_break_stage` | The stage of that break, `none`, or `cannot_tell` | 3, 4 |
| H1 | `first_break_step` | Only for `node_fma`; otherwise empty | 4 |
| H1 | `mode` | One mode, `none`, `unresolved`, or empty (for CANNOT_TELL) | 4, 7 |
| H2 | `occurred` | `yes`, `no`, or `cannot_tell` | 5 |
| H2 | `evidence` | Where you saw it; required for `yes` and `no`, optional for `cannot_tell` | 5 |
| H2 | `best_mode` | Only for `yes`: one mode or `unresolved` | 5, 7 |
| both | `confidence` | 1, 2, or 3 | 6 |
| both | `minutes` | Minutes spent on the item | 6 |
| both | `note` | One sentence when required | 6 |

## 1. Tasks and procedure

An LLM judge labeled failures in 111 agent trajectories. You check these labels in two tasks:

- **H1 (40 trajectories):** find the first structural break in each trajectory. You do not see the LLM labels.
- **H2 (70 LLM flags):** decide whether each flag describes a failure that really occurred.

**Procedure:**
1. Label the pilot in `answer_sheet_1_PILOT.xlsx`: 5 trajectories (Pilot_H1) and 7 flags (Pilot_H2). Pilot items are not used in the results.
2. We meet, compare the pilot labels, and revise this guideline once. It is then frozen as v1.0.
3. Label `answer_sheet_2_H1.xlsx` and send it. H1 is then locked.
4. After both H1 sheets are locked, you receive `answer_sheet_3_H2.xlsx`. Label it and send it.
5. Your sheets as first submitted are used to measure agreement between the two annotators.
6. We discuss each disagreement and agree on one label. We do not vote. A disagreement that stays unresolved is recorded as unresolved.

**Rules:**
- Label independently.
- Put your initials at the end of each file name (for example `answer_sheet_2_H1_YO.xlsx`).
- Do not open the FMA outputs (`fma_report`, `fma_cache`) or the `keys/` folder.
- Do not use an LLM.
- Do not discuss items with the other annotator until both sheets are submitted.
- Take a break every 45 minutes.

## 2. Reading a trajectory (both tasks)

- `viewer/Q<id>.html` shows one trajectory, node by node, in execution order.
  - **S*k*** is a source node. It executes step *k* of the plan.
  - **V_S*k*** is the verifier of S*k*.
  - **R_S*k*** is the recovery node. It re-runs S*k* with the recovery suggestion.
- Self-reviews and verifier outputs are written by the system and can be wrong. They are folded. Open them only after you have judged the source node yourself.
- Long raw sensor data is cut.
- Label only what the trajectory shows. Judge each node's task (shown at the top of the node) in light of the user request.
- **Judge each node at its exit.** An error that the same node repairs in a later step is not a failure.

## 3. Stages (both tasks)

A stage says where in the pipeline a failure happens. The rows are in the order used to break ties in H1 (Section 4, step 4).

| Stage | Node | The failure is that … |
|---|---|---|
| handoff_payload | S*k* (receiver) | the upstream node had information that S*k* needed and had to supply it, and S*k* did not receive it. |
| handoff_usage | S*k* (receiver) | S*k* received useful information from upstream and did not use it. |
| node_fma | S*k* | S*k* fails its own task, for example wrong tool or arguments, an unsupported or wrong answer, or stopping early. |
| verifier_miss | V_S*k* | the verifier misses a failure that is visible in the logs of S*k*, or reports a failure that did not occur. |
| aggregation_loss | V_S*k* | the node-level diagnosis drops or blurs the root failure found in the step-level diagnoses. |
| diagnosis_to_recovery | V_S*k* | the recovery suggestion does not follow from the diagnosis, or is too vague to act on. |
| recovery_execution | R_S*k* | the recovery node does not carry out the suggestion properly: wrong fault, wrong probe, or an improper stop. |

A subject such as `S2<-prev` (in H2) means the handoff into S2.

## 4. H1: find the first break

A **break** occurs when a node:
- ends with a required output that is missing, incorrect, or not supported by its observations, or
- fails a required transfer, verification, or recovery action.

**Procedure:**
1. Read the nodes in execution order. Read each node through its final output before you judge it.
2. Find the earliest node that has a break. A later recovery node does not undo an earlier break.
3. If the break involves a handoff, decide first what the upstream node had to supply and what the receiver actually received.
   - If the upstream node failed its own task, the break is that earlier failure: `node_fma` at the upstream node.
   - A usable file path counts as supplied, unless the task explicitly requires the file contents.
   - Do not require the sender to do work that is assigned to the receiver.
4. Choose the stage (Section 3). If two stages apply to the same node, choose the one that comes first in the table.
5. If the stage is `node_fma`, choose the step: the earliest step that shows the defect still present at node exit. If the node never takes a required action, choose the step where the node finishes.
6. Choose the mode (Section 7).

**What to enter:**

| Outcome | `first_break_node` | `first_break_stage` | `first_break_step` | `mode` |
|---|---|---|---|---|
| A break is found | The node (Section 3) | The stage | Step number for `node_fma`; empty otherwise | One mode, or `unresolved` |
| No node has a break, and the evidence is enough to decide | NONE | `none` | empty | `none` |
| Missing evidence prevents you from finding the earliest break, even if a later break is certain | CANNOT_TELL | `cannot_tell` | empty | empty |

## 5. H2: judge one flag

Each row gives one LLM flag: the stage, the subject node, and the LLM's reason. The LLM's mode is hidden. The "open" link goes to the subject node.

Judge the flagged event on its own. The H1 rules on the earliest node and on the stage order do not apply.

**Procedure:**
1. Open the subject node and read the stage definition (Section 3).
2. Decide whether the central failure in the reason, with its essential facts, is supported at that node and stage. A wrong detail that does not change the failure does not matter.
3. Enter the result:

| `occurred` | When | `evidence` | `best_mode` |
|---|---|---|---|
| `yes` | The failure is supported at the stated node and stage | Required, for example `S2 step 3` or `V_S1 node-level diagnosis` | One mode, or `unresolved` (Section 7) |
| `no` | The evidence contradicts the failure, or the failure belongs to another node or stage | Required | empty |
| `cannot_tell` | Essential evidence is not in the viewer | Optional: where you looked | empty |

## 6. Columns in both tasks

| Column | What to enter |
|---|---|
| `confidence` | 3 = clear evidence. 2 = one reading is more plausible. 1 = competing readings remain. |
| `minutes` | The minutes you spent on the item. |
| `note` | One sentence. Required when: confidence is 1 or 2; you chose CANNOT_TELL or `cannot_tell` (say what evidence is missing); you chose `unresolved` (name both modes). |

## 7. Choosing a mode

- Choose the mode that names the cause, not a later symptom.
- Prefer a specific mode over 1.1, which is generic.
- If the evidence cannot separate two modes, choose `unresolved` and name both in `note`.

| Code | Name | The failure is that … |
|---|---|---|
| 1.1 | Disobey task specification | an explicit requirement or constraint of the task is not met. |
| 1.2 | Disobey role specification | an agent acts outside its assigned role. |
| 1.3 | Step repetition | a step that was already done is repeated without need. |
| 1.4 | Loss of conversation history | recent context is lost, and the agent goes back to an earlier state. |
| 1.5 | Unaware of termination conditions | the agent does not stop when it is done or when no progress is possible. |
| 1.6 | Premature termination | the agent stops before the objective is met. |
| 2.1 | Conversation reset | the interaction restarts, and progress is lost. |
| 2.2 | Fail to ask for clarification | the agent continues despite ambiguity or missing information. |
| 2.3 | Task derailment | the agent works on a different or irrelevant task. |
| 2.4 | Information withholding | an agent has needed information and does not pass it on. |
| 2.5 | Ignored other agent's input | an agent does not use useful input from another agent. |
| 2.6 | Action-reasoning mismatch | the action contradicts the stated reasoning. |
| 3.1 | Failure signal miss or misdetection | a verifier misses a visible failure signal, or reports one that is not there. |
| 3.2 | Failure root not isolated | a verifier sees that something is wrong and does not locate the earliest root. |
| 3.3 | Failure representation breakdown | a diagnosis loses the order or the causal links between failure signals. |
| 3.4 | Diagnosis compression mismatch | the diagnosis given to recovery is too compressed or too detailed to use. |
| 3.5 | Unsupported fault hypothesis | the diagnosis gives no grounded fault hypothesis that recovery can use. |
| 3.6 | Missing upstream repair signal | the diagnosis does not say that the fault comes from upstream and needs upstream repair or stopping. |
| 4.1 | Fault misidentification | recovery acts on the wrong fault, or acts without determining the fault. |
| 4.2 | Incorrect probe selection | recovery uses the wrong tool, test, or query for its fault hypothesis. |
| 4.3 | Unsafe or improper termination | recovery stops too early, too late, or in an inconsistent state. |

**Pairs that are easy to confuse:**
- 1.1 vs 2.3: the agent works on the right task and misses a requirement (1.1), or works on a different task (2.3).
- 1.5 vs 1.6: it does not stop when it should (1.5), or it stops too soon (1.6).
- 3.1 vs 3.2: the verifier misses the failure (3.1), or sees it and does not locate the root (3.2).
- 4.1 vs 4.2: recovery targets the wrong fault (4.1), or the right fault with the wrong probe (4.2).
