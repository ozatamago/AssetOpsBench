# Readability audit of GUIDELINE v0.3

Both language versions share the same structural problems. Line references below use the English version. Corresponding Japanese lines are offset by +2.

## 1. Diagnosis

**The principal problem is that the document organizes information by topic, while annotators retrieve information by answer-sheet column.** Duplication is comparatively minor.

### (a) Scattering

| Concept | Locations | Problem |
|---|---|---|
| Handoffs | §3 L44–48, 50, 67–68 | Determining responsibility, selecting the stage, and identifying the recorded node require three lookups. |
| Missing evidence | §3 L57–60, 62 | One decision determines four fields. Its consequences are distributed across their definitions. |
| Notes | §3 L62, §4 L83, §5 L87 | Looking up `note` alone misses the requirement to name both competing modes, even at confidence 3. |
| Mode selection | §3 L60, §4 L82, §5 L87–117 | Applicability, selection criteria, and distinctions between similar modes are separated. |
| Time recording | §2 L31 | Both pilot sheets contain `minutes`, yet neither field table mentions it. |
| Study sequence | §2 L22–30, §6 L121–123 | The pilot, submission, independence, and adjudication protocol requires reading both ends of the document. |

### (b) Duplication

- Same-node repair appears in §3 L42 and §4 L80.
- Selecting the best causal mode appears in §3 L60, §4 L82, and §5 L87.
- The two-mode ambiguity rule appears in §3 L60 and §5 L87, but only the latter specifies note contents.
- Independent labeling appears in §2 L27–30 and §6 L122.

Some repetition is useful at the point of decision. The greatest risk is **partial repetition**, where one occurrence appears sufficient but omits a condition.

### (c) Other causes

- **Overloaded cells.** `occurred` (§4 L80) combines three verdicts, factual tolerance, judgment scope, two H1 exceptions, and repair handling. `first_break_node` (§3 L57) also governs other columns.
- **Forward dependencies.** Stage priorities (§3 L49–51) precede stage definitions (L64–72). The source-stage table then reverses their priority order.
- **Unclear relationship between classifications.** Stages (L64–72) and modes (L89–111) sometimes describe nearly identical events, particularly `verifier_miss` and 3.1. Their distinct purposes and relationship are implicit.
- **Task-specific rules obscure shared concepts.** H2 requires stage judgments, yet stage definitions sit inside H1. Conversely, H1 priorities must never govern H2.

For repeated lookup, I rank dispersed field dependencies first, overloaded verdict cells second, and stage–mode navigation third. Administrative scattering primarily affects initial reading.

## 2. Proposed outline and complete relocation map

| New section | Old location → contents |
|---|---|
| **1. Tasks and study protocol** | §1 L1–9, §2 L21–30 and break schedule L31, §6 L119–123 → purpose, counts, blinding, file handling, independence, pilot, freezing, submission, agreement and adjudication. Preserve Japanese L3 conventions. |
| **2. Reading the evidence** | §1 L11, §2 L15–20, shared repair rule L42/80 → viewer, node types, evidence limitations, inspection order and same-node repairs. |
| **3. Stage and node reference** | §3 L64–72 → all seven definitions, recorded nodes and examples, with nonbinding mode pointers. |
| **4. H1 — Find and record the first break** | §3 L35–51, L53–60 → definition, task scope, exit judgment, later recovery, chronology, handoff exceptions, priorities, field dependencies and step selection. |
| **5. H2 — Evaluate one flag** | §4 L76–82 → row interpretation, independent event judgment, H1 exclusions, all verdict criteria, evidence locations and mode eligibility. |
| **6. Completing either row** | §2 L31, §3 L61–62, §4 L83, §5 L87 → confidence, minutes, every note trigger, length and required contents. |
| **7. Choosing a failure mode** | §3 L60, §4 L82, §5 L87–117 → causal selection, specificity, ambiguity, all 21 definitions and four confusing pairs. |

## 3. Presentation

- **Numbered procedures:** study sequence, H1 search and handoff decisions, H2 evaluation.
- **Tables:** stage reference, H1 outcome × field requirements, H2 verdict × field requirements, mode catalogue and confusing pairs. Distinguish mandatory blanks from optional entries. Avoid inventing stage–mode restrictions.
- **Short reference card:** place a printed column index first, following each sheet’s actual column order, with section numbers, conditional entry reminders and note triggers. Keep full definitions in their designated sections.

This supports a ten-minute initial reading and subsequent direct lookup without requiring hyperlinks.

*Verification: checked both guidelines and pilot-sheet columns. Opus reviewed the structural map. Fable execution was blocked by the approval process, so this remains an annotation-workflow assessment without Fable approval for manuscript changes. No files were modified or keys accessed.*

