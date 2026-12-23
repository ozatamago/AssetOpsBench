## 1. Rule preservation

**No major decision rule was lost.** The break definition, chronological ordering, tie-breaking, handoff exceptions, confidence scale, and adjudication procedure are preserved.

### Changes requiring attention

| Rule | v0.3 | v0.4 | Assessment |
|---|---|---|---|
| H2 evidence | “`yes` と `no` のときは必須” | “empty” for `cannot_tell` | Previously optional, now prohibited. |
| Missing evidence | “1 文で書きます” | “say what evidence is missing” | New content requirement for both tasks. |
| Mode 2.2 | “確かめずに進む” | “continues despite ambiguity or missing information” | Drops the failure to seek clarification. Proceeding after unsuccessful clarification could now qualify. |
| Independent labeling | “2 人が独立に付けます” | “Do not discuss items … until both sheets are submitted” | Explicit independence requirement omitted, although safeguards remain. |

### Intended?

- **H2 note:** “H1 と同じ” → “CANNOT_TELL or `cannot_tell`.” Makes the H2 requirement explicit.
- **H2 `best_mode`:** “その失敗を最もよく表す mode” → “One mode, or `unresolved`.” Already implicit in v0.3 §5.
- **Stage reference:** No equivalent → “Modes the LLM could use (reference only).” Human choice remains unrestricted.
- **Same-node repair:** “同じノードが後で直した誤りは、失敗ではありません” → “An error that the same node repairs in a later step is not a failure.” Equivalent, now shared.

## 2. New ambiguities and duplication

- **Potential loss of H2 blinding.** §5 says “The LLM's mode is hidden,” but §3 reveals the only possible mode for `handoff_usage` (2.5) and `verifier_miss` (3.1). Other stages also narrow the possibilities. This could influence independent mode judgments.
- §0 omits the empty H1 `mode` required for CANNOT_TELL in §4.
- §0 claims “Each rule is written once,” but conditional entry rules recur in §§4–5, and the `unresolved` note requirement appears in §§6–7.

## 3. Workbook verification

**All input headers match exactly, including order.**

- `Pilot_H1`: E–K, seven columns.
- `Pilot_H2`: G–L, six columns.

However, the H2 `best_mode` dropdown includes `none`, which §5 disallows. Also, “using the drop-down lists” overgeneralizes because step, evidence, minutes, and note require direct entry.

I verified the workbook headers and validation ranges. I did not independently verify the stage-mode mappings against the FMA prompts.