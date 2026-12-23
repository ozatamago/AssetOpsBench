## 1. Unresolved v0.1 points

All other points are resolved in the revised materials or explicitly addressed in the protocol.

- **H1 blinding.** H2 is already visible in the workbook, and 19 trajectories overlap H1. Release H2 separately after both H1 submissions are locked.
- **Mode uncertainty.** §5 still forces a choice between equally supported modes.
- **Step agreement.** `score.py` still includes handoff events whenever both annotators enter a source step.
- **Abstention.** Contrary to `PROTOCOL.md`, `score.py` includes `cannot_tell` in κ. It also treats missing H1 modes as `none` when computing major-category agreement.
- **Clustering.** Overall H2 precision uses trajectory resampling, but H2 agreement intervals still resample individual flags.
- **Author disclosure.** Compensation and ethics review remain pending.

## 2. New ambiguities or contradictions

**§3 — “CANNOT_TELL if essential evidence is missing.”**

Replace with “Choose CANNOT_TELL if missing evidence prevents identifying the earliest break, even when a later break is certain. Leave step and mode blank.”

**§3 — “For a missing action, enter the step where the node finishes.”**

Replace with “For an omitted source action, enter the terminating step. Leave step blank for handoff, verifier and recovery events.”

**§3 — “the upstream node had to supply information that S*k* needed”**

This can also satisfy the upstream node’s missing-output definition.

Replace with “If the upstream node failed its own assigned task, record that earlier failure. Use handoff_payload when required information was available upstream but did not reach the receiver.”

**§4 — “the central failure in the reason and its essential facts are supported”**

Add “Judge the flagged event independently of H1’s earliest-node and stage-priority rules. An incorrect mode alone does not invalidate an event. Ignore errors repaired within the same node.”

**§5 — “If two modes fit equally, choose one and name the other in `note`.”**

Replace with “If the evidence cannot distinguish modes, select `unresolved` and list the candidates in `note`.” Add this option to both mode dropdowns.

## 3. Further cuts

- Delete “You do not need it” after the sensor-data truncation notice. The abstention rule covers missing evidence.
- Delete “The guideline is then frozen (v1.0)” from §6 and put the version number beside the existing freeze instruction in §2.

I inspected the workbook, sample CSVs, scripts, Q10 and Q428. I did not open `keys/`.