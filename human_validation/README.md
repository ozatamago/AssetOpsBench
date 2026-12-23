# Human validation of the staged FMA labels

| Path | What it is | Give to annotators? |
|---|---|---|
| `annotation_package/` | GUIDELINE.md, viewers, the pilot and H1 answer sheets | Yes, at the start |
| `release_after_H1/answer_sheet_3_H2.xlsx` | The H2 answer sheet. Copy it into `annotation_package/` after both H1 sheets are locked (the links point to `viewer/`) | Yes, after H1 |
| `keys/` | LLM first breaks (both rules), all flags with modes, stratum counts | **No** |
| `sample/` | The sampled items | No (H2 items show the LLM reasons) |
| `PROTOCOL.md` | Design, analysis, and checklist notes for the authors | No |
| `scripts/` | `sample_items.py` → `build_materials.py` → `score.py` | — |
| `gpt_exchanges/` | Two review rounds with Astra 6.3 (gpt-6.3-astra via Codex CLI, read-only, no access to keys/) | — |

Rebuild: `python3 scripts/sample_items.py --track1 <track1_result> --out .`, then `python3 scripts/build_materials.py --track1 <track1_result> --out .`.
Score: `python3 scripts/score.py --a <dir A> --b <dir B> [--ref <dir adjudicated>] --keys keys`.
