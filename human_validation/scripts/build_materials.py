"""Build the annotation materials: one HTML viewer per trajectory and the answer workbook.

The viewers show only the system's own trajectory (agent steps, verifier and recovery outputs).
They never show the FMA flags, so the same viewer is used for the blind H1 task.

Usage:
  python3 build_materials.py --track1 <path to track1_result> --out <human_validation dir>
"""

import argparse
import csv
import html
import json
import os

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

RUN = "[ReAct_CD][oracle_verify_recovery]Model_16"
STAGES = ["node_fma", "handoff_payload", "handoff_usage", "verifier_miss", "aggregation_loss",
          "diagnosis_to_recovery", "recovery_execution"]
MODES = [
    "1.1 Disobey task specification", "1.2 Disobey role specification", "1.3 Step repetition",
    "1.4 Loss of conversation history", "1.5 Unaware of termination conditions",
    "1.6 Premature termination", "2.1 Conversation reset", "2.2 Fail to ask for clarification",
    "2.3 Task derailment", "2.4 Information withholding", "2.5 Ignored other agent's input",
    "2.6 Action-reasoning mismatch", "3.1 Failure signal miss or misdetection",
    "3.2 Failure root not isolated", "3.3 Failure representation breakdown",
    "3.4 Diagnosis compression mismatch", "3.5 Unsupported fault hypothesis",
    "3.6 Missing upstream repair signal", "4.1 Fault misidentification",
    "4.2 Incorrect probe selection", "4.3 Unsafe or improper termination",
]
MODE_NAME = {m.split(" ", 1)[0]: m for m in MODES}
FOLD = 1500  # characters shown before a long text is folded
CAP = 12000  # characters kept at most (the rest is raw sensor data)

CSS = """
body{font-family:-apple-system,Helvetica,Arial,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;
     line-height:1.45;color:#222}
h1{font-size:20px} h2{font-size:17px;margin-top:28px;padding:6px 8px;background:#eef2f7;border-left:4px solid #4a6fa5}
.meta{color:#555;font-size:13px} .step{border:1px solid #ddd;border-radius:6px;padding:8px 10px;margin:8px 0}
.lab{font-weight:600;color:#4a6fa5} pre{white-space:pre-wrap;word-break:break-word;background:#fafafa;
     padding:6px;border-radius:4px;font-size:12.5px;margin:4px 0}
.note{font-size:13px;color:#7a5a00;background:#fff8e1;padding:6px 8px;border-radius:4px}
nav a{margin-right:10px;font-size:13px} details summary{cursor:pointer;color:#4a6fa5;font-size:12.5px}
"""


def text(x):
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    return json.dumps(x, indent=1, ensure_ascii=False)


def block(label, x):
    t = text(x).strip()
    if not t:
        return ""
    if len(t) <= FOLD:
        body = f"<pre>{html.escape(t)}</pre>"
    else:
        rest = t[FOLD:CAP]
        cut = (f"\n[... {len(t) - CAP:,} more characters not shown: raw data, not needed for "
               f"the judgment]") if len(t) > CAP else ""
        body = (f"<pre>{html.escape(t[:FOLD])} …</pre><details><summary>show the rest "
                f"({len(t):,} characters in total)</summary><pre>{html.escape(rest + cut)}</pre></details>")
    return f'<div><span class="lab">{label}</span>{body}</div>'


def fold(summary, inner):
    return f'<details class="note"><summary>{summary}</summary>{inner}</details>'


def node_html(n):
    nid = n["node_id"]
    out = [f'<h2 id="{nid}">{nid} — {html.escape(str(n.get("agent_name", "")))}</h2>',
           f'<div class="meta">Task given to this node: {html.escape(str(n.get("task_description", "")))}</div>']
    lg = n.get("logs") if isinstance(n.get("logs"), dict) else {}
    steps = lg.get("trajectory") if isinstance(lg.get("trajectory"), list) else None
    if steps:
        for i, s in enumerate(steps, 1):
            out.append(f'<div class="step"><b>Step {i}</b>'
                       + block("Thought", s.get("thought")) + block("Action", s.get("action"))
                       + block("Observation", s.get("observation")) + "</div>")
        out.append(block("Final answer of the node", lg.get("final_answer")))
        rv = lg.get("reviews")
        if rv:
            out.append(fold("Self-review written by the system (may be wrong; open it only after "
                            "you have judged this node yourself)", block("Self-review", rv)))
    else:
        # Verifier nodes: step-level diagnoses in the logs; node-level diagnosis and the
        # recovery suggestion in the response. Folded to reduce anchoring.
        resp = n.get("response") if isinstance(n.get("response"), dict) else {"output": n.get("response")}
        vl = lg.get("verification_logs") if isinstance(lg.get("verification_logs"), dict) else {}
        steps_d = []
        for it in vl.get("step_analysis_logs") or []:
            if isinstance(it, dict):
                steps_d.append(it.get("parsed_step_diagnosis") or it.get("parsed_verification_result") or {})
        inner = (block("Step-level diagnoses", steps_d if steps_d else "(none recorded)")
                 + block("Node-level diagnosis", resp.get("diagnosis"))
                 + block("Recovery suggestion", resp.get("recovery_suggestion"))
                 + "".join(block(k, v) for k, v in resp.items() if k not in ("diagnosis", "recovery_suggestion")))
        out.append(fold("Verifier output: step-level diagnoses, node-level diagnosis, recovery "
                        "suggestion (open it after you have judged the source node)", inner))
    return "\n".join(out)


def build_viewer(tj, path):
    nodes = tj["trajectory"]
    nav = " ".join(f'<a href="#{n["node_id"]}">{n["node_id"]}</a>' for n in nodes)
    doc = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Q{tj['id']}</title>"
           f"<style>{CSS}</style></head><body><h1>Trajectory Q{tj['id']}</h1>"
           f"<p><b>User request:</b> {html.escape(str(tj.get('text', '')))}</p>"
           f"<p class='meta'>Execution order: {' → '.join(n['node_id'] for n in nodes)}. "
           f"S = source node (executes a plan step), V_S = verifier of that node, "
           f"R_S = recovery of that node.</p><nav>{nav}</nav>"
           + "\n".join(node_html(n) for n in nodes) + "</body></html>")
    with open(path, "w") as fh:
        fh.write(doc)


def read_csv(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def style_sheet(ws, widths, n_rows, input_cols):
    head = PatternFill("solid", fgColor="DDE5F0")
    inp = PatternFill("solid", fgColor="FFF8E1")
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[ws.cell(1, i).column_letter].width = w
        ws.cell(1, i).font = Font(bold=True)
        ws.cell(1, i).fill = head
        ws.cell(1, i).alignment = Alignment(wrap_text=True, vertical="top")
    for r in range(2, n_rows + 2):
        for c in range(1, len(widths) + 1):
            ws.cell(r, c).alignment = Alignment(wrap_text=True, vertical="top")
            if c in input_cols:
                ws.cell(r, c).fill = inp
    ws.freeze_panes = "C2"


def add_list(ws, col_letter, n_rows, formula):
    dv = DataValidation(type="list", formula1=formula, allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"{col_letter}2:{col_letter}{n_rows + 1}")


def h1_sheet(wb, name, items):
    ws = wb.create_sheet(name)
    cols = ["item", "qid", "viewer", "nodes (execution order)", "first_break_node", "first_break_stage",
            "first_break_step", "mode", "confidence", "minutes", "note"]
    ws.append(cols)
    for it in items:
        ws.append([it["item"], it["qid"], "open", it["nodes"], None, None, None, None, None, None, None])
        c = ws.cell(ws.max_row, 3)
        c.hyperlink = f"viewer/Q{it['qid']}.html"
        c.font = Font(color="1F4E99", underline="single")
    n = len(items)
    # Node choices differ per trajectory, so each row gets its own list.
    for r, it in enumerate(items, 2):
        dv = DataValidation(type="list", formula1='"' + ",".join(it["nodes"].split() + ["NONE", "CANNOT_TELL"]) + '"',
                            allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"E{r}")
    add_list(ws, "F", n, "Lists!$A$2:$A$10")
    add_list(ws, "H", n, "Lists!$B$2:$B$24")
    add_list(ws, "I", n, '"1,2,3"')
    style_sheet(ws, [6, 7, 7, 34, 14, 22, 10, 32, 10, 9, 40], n, {5, 6, 7, 8, 9, 10, 11})


def h2_sheet(wb, name, items):
    ws = wb.create_sheet(name)
    # The LLM mode is not shown, so that best_mode is chosen independently (it is in keys/).
    cols = ["item", "flag_id", "viewer", "stage", "subject", "LLM reason",
            "occurred", "evidence", "best_mode", "confidence", "minutes", "note"]
    ws.append(cols)
    for it in items:
        node = it["subject"].split("<-")[0].strip()
        ws.append([it["item"], it["flag_id"], "open", it["stage"], it["subject"], it["reason"],
                   None, None, None, None, None, None])
        c = ws.cell(ws.max_row, 3)
        c.hyperlink = f"viewer/Q{it['qid']}.html#{node}"
        c.font = Font(color="1F4E99", underline="single")
    n = len(items)
    add_list(ws, "G", n, '"yes,no,cannot_tell"')
    add_list(ws, "I", n, "Lists!$C$2:$C$23")
    add_list(ws, "J", n, '"1,2,3"')
    style_sheet(ws, [6, 26, 7, 18, 10, 64, 11, 16, 30, 10, 9, 36], n, {7, 8, 9, 10, 11, 12})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track1", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s = os.path.join(a.out, "sample")
    h1, h2 = read_csv(os.path.join(s, "h1_items.csv")), read_csv(os.path.join(s, "h2_items.csv"))
    p1, p2 = read_csv(os.path.join(s, "pilot_traj_items.csv")), read_csv(os.path.join(s, "pilot_flag_items.csv"))

    pkg = os.path.join(a.out, "annotation_package")
    os.makedirs(os.path.join(pkg, "viewer"), exist_ok=True)
    qids = {r["qid"] for r in h1 + h2 + p1 + p2}
    for q in sorted(qids, key=int):
        tj = json.load(open(os.path.join(a.track1, "trajectory", RUN, f"Q_{q}_trajectory.json")))
        build_viewer(tj, os.path.join(pkg, "viewer", f"Q{q}.html"))

    # Three workbooks: the H2 workbook is released only after both H1 sheets are locked.
    for fname, sheets in [("answer_sheet_1_PILOT.xlsx", [("Pilot_H1", h1_sheet, p1), ("Pilot_H2", h2_sheet, p2)]),
                          ("answer_sheet_2_H1.xlsx", [("H1", h1_sheet, h1)]),
                          ("answer_sheet_3_H2.xlsx", [("H2", h2_sheet, h2)])]:
        wb = Workbook()
        lists = wb.active
        lists.title = "Lists"
        lists.append(["stage", "mode", "mode_h2"])
        st_l = STAGES + ["none", "cannot_tell"]
        md_l = MODES + ["none", "unresolved"]
        h2_l = MODES + ["unresolved"]  # H2 best_mode is filled only for "yes", so "none" is not offered
        for i in range(max(len(st_l), len(md_l))):
            lists.append([st_l[i] if i < len(st_l) else None, md_l[i] if i < len(md_l) else None,
                          h2_l[i] if i < len(h2_l) else None])
        for name, fn, items in sheets:
            fn(wb, name, items)
        wb.move_sheet("Lists", offset=len(sheets))
        # The H2 workbook is kept apart; copy it into annotation_package/ when H1 is locked.
        dest = pkg if "H2" not in fname else os.path.join(a.out, "release_after_H1")
        os.makedirs(dest, exist_ok=True)
        wb.save(os.path.join(dest, fname))
    print("viewers:", len(qids), "->", pkg)


if __name__ == "__main__":
    main()
