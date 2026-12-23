# Review request: annotation guideline (act as an experienced annotation-study designer and an ARR/NeurIPS D&B reviewer)

Read `./annotation_package/GUIDELINE.md` (draft v0.1). You may also look at `./sample/*.csv`, `./scripts/*.py`, and one or two viewers in `./annotation_package/viewer/` (e.g. Q10.html) to see what annotators see. Do NOT open `./keys/`.

## Context
- Paper: staged failure-mode analysis (FMA) of Plan-Execute agent trajectories on an industrial asset-operations benchmark. An LLM judge (gpt-oss-120b) emits flags in 7 stages (node_fma, handoff_payload, handoff_usage, verifier_miss, aggregation_loss, diagnosis_to_recovery, recovery_execution), with MAST-derived modes 1.1–4.3. A flag = (stage, subject node, mode, reason).
- The previous version was rejected at NeurIPS E&D because no human validation of LLM labels existed. We will resubmit to ARR (ACL Rolling Review).
- The paper's headline: "95.5% of first structural breaks are at source-node execution (node_fma)". The LLM-side first break is computed by a rule: the first stage in the fixed stage order above that has any flag (so a node_fma flag at S3 beats a handoff flag at S2). We will compare the human label with both this rule and a chronological rule (earliest node in execution order).
- Two annotators (authors; ~5 h each this weekend). H1: 40 trajectories (stratified; all 5 non-node_fma cases included), blind. H2: 140 flags, 20 per stage, simple random. Pilot: 5 trajectories + 7 flags.
- Literature practices we want to follow: Who&When (ICML 2025: decisive error = earliest step whose correction would turn failure into success; confident/uncertain flag; consensus adjudication), ProcessBench (earliest erroneous step or −1), PRM800K (neutral label; gold items), MAST (NeurIPS 2025 D&B: calibration rounds, κ 0.79–0.88), AgentRewardBench (uncertain flag; precision as main metric), EvalGen (criteria drift → pilot then freeze), Judging the Judges (report % agreement plus chance-corrected stat), NeurIPS checklist items 14–16 / ARR Responsible NLP checklist D1–D5 (full instructions in appendix, annotator info, pay, consent).

## The author's requirement
The guideline must be BOTH concise (annotators read it in ≤10 minutes; ideally ≤2 pages excluding the mode table) AND complete (every label field has an operational rule; no situation forces an annotator to guess the rule; it can be printed verbatim in the appendix).

## What I want from you
1. Gaps: situations an annotator will meet in these trajectories that the guideline does not decide (be concrete; cite the viewer you looked at if possible). Rank by how much they would hurt agreement.
2. Ambiguities: sentences that two annotators would read differently. Quote them and propose a replacement.
3. Cuts: text that can be removed or shortened without losing a rule.
4. Validity threats in the design (e.g., H1 definition vs the LLM's rule, H2 verification bias, author-annotators, stratified sample, step-level labels for verifier nodes) and the minimal fix for each that fits ~5 h per annotator.
5. Whether the first-break definition should be counterfactual (Who&When-style "decisive") or descriptive (first point it goes wrong); recommend one for THIS comparison.
Answer in English, ≤1,000 words, as a numbered list with concrete replacement text where relevant. Do not rewrite the whole guideline.
