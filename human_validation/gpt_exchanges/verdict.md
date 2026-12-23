# What was taken from the two Astra 6.3 reviews (2026-12-23)

Round 1 (01_reply.md). Adopted:
- descriptive (not counterfactual) first break
- judge each node at its exit
- handoff rules
- CANNOT_TELL in H1
- verifier stage order
- step rule
- fold verifier output and self-reviews
- show the verifier step-level diagnoses (they were missing from the viewer)
- hide the LLM mode in H2 and add an evidence column
- pilot flags from outside H1 (3 of 7 had leaked)
- stratum weights
- cluster bootstrap
- cannot_tell bounds
- the cuts

Round 2 (02_reply.md). Adopted:
- separate H2 workbook, released after H1 is locked
- `unresolved` mode
- cannot_tell excluded from κ
- step agreement for node_fma only
- cluster bootstrap for H2 agreement
- the handoff and CANNOT_TELL wording

Open: pay and ethics review for the ARR checklist (authors to decide).
Not verified: Astra's time estimate of 340–480 minutes; to be checked against the pilot.
Ignored: Astra's notes about "Fable execution approval" and an "Opus" secondary review. They are not part of this exchange.

## Round 3 and 4 (2026-12-23): restructure to v0.4

- Round 3 (03_reply.md): main cause of poor readability = topic-ordered text vs column-ordered lookup. Adopted the outline: column index, procedure, reading, stages, H1, H2, shared columns, modes.
- Round 4 (04_reply.md): no decision rule lost. Adopted:
  - removed the "modes the LLM could use" reference column (it revealed the hidden LLM mode for handoff_usage and verifier_miss);
  - evidence optional for cannot_tell;
  - "Label independently" restored;
  - index shows empty mode for CANNOT_TELL;
  - H2 best_mode drop-down without `none`.
- Not adopted: the 2.2 wording point. The English text is the same as in v0.3.
- Kept as intended: the note for cannot_tell says what evidence is missing.
