#!/usr/bin/env python3
"""A1 step 2-4: per-run plan-time tokens (exp/*_time_token.txt) and executor tokens
(trajectory/*/Q_*_trajectory.json, logs.info.model_stats) for SPIN-a ([SPIN]Model_16)
and BASE ([BASE]Model_16).  Read-only on the repository.  No API calls.

Outputs (next to this script):
  plan_tokens_per_run.csv   long format, one row per (qid, system)
  parity_by_system.csv      even-value share of total_input/generated_tokens per exp/ folder
"""
import csv
import json
import os
import re

R = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
RES = os.path.join(R, "benchmark/cods_track1/track1_result")
EXP = os.path.join(RES, "exp")
TRAJ = os.path.join(RES, "trajectory")
ENTRY = os.path.join(R, "benchmark/cods_track1/entrypoint_spin.sh")
OUT = os.path.join(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")), "derived")
os.makedirs(OUT, exist_ok=True)

# Systems compared in A1, and whether their exp/ token totals are halved (see summary.md, Step 2).
SYSTEMS = {"SPIN-a": ("[SPIN]Model_16", True), "BASE": ("[BASE]Model_16", False)}


def leaked_set():
    with open(ENTRY) as f:
        lines = f.read().splitlines()
    line73 = lines[72]  # 1-based line 73
    m = re.search(r'--utterance_ids "([0-9,]+)"', line73)
    store_ids = {int(x) for x in m.group(1).split(",")}
    assert len(store_ids) == 39, len(store_ids)
    fewshot = set(range(1, 8))
    return store_ids | fewshot, store_ids, fewshot


def load_exp(folder):
    d = {}
    p = os.path.join(EXP, folder)
    for fn in os.listdir(p):  # os.listdir: folder names contain brackets
        m = re.match(r"Model_\d+_Q_(\d+)_time_token\.txt$", fn)
        if not m:
            continue
        with open(os.path.join(p, fn)) as f:
            o = json.load(f)
        d[int(m.group(1))] = o
    return d


def load_exec(folder):
    """Executor tokens per run = sum over executed steps of logs.info.model_stats
    (same extraction as R/make_table_2.py::extract_model_stats / summarize_run)."""
    d = {}
    p = os.path.join(TRAJ, folder)
    for fn in os.listdir(p):
        m = re.match(r"Q_(\d+)_trajectory\.json$", fn)
        if not m:
            continue
        with open(os.path.join(p, fn)) as f:
            o = json.load(f)
        sent = recv = calls = steps = 0
        for t in o.get("trajectory") or []:
            if not isinstance(t, dict):
                continue
            steps += 1
            ms = ((t.get("logs") or {}).get("info") or {}).get("model_stats") or {}
            def gi(k):
                try:
                    return int(ms.get(k, 0))
                except Exception:
                    return 0
            sent += gi("tokens_sent"); recv += gi("tokens_received"); calls += gi("api_calls")
        d[int(m.group(1))] = dict(sent=sent, recv=recv, calls=calls, steps=steps)
    return d


def parity_table():
    rows = []
    for folder in sorted(os.listdir(EXP)):
        e = load_exp(folder)
        if not e:
            continue
        vin = [o["total_input_tokens"] for o in e.values()]
        vout = [o["total_generated_tokens"] for o in e.values()]
        rows.append(dict(
            exp_folder=folder, n=len(vin),
            even_input=sum(v % 2 == 0 for v in vin),
            even_input_share=round(sum(v % 2 == 0 for v in vin) / len(vin), 3),
            even_output=sum(v % 2 == 0 for v in vout),
            even_output_share=round(sum(v % 2 == 0 for v in vout) / len(vout), 3),
            mean_input=round(sum(vin) / len(vin), 1),
            mean_output=round(sum(vout) / len(vout), 1),
        ))
    with open(os.path.join(OUT, "parity_by_system.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    return rows


def main():
    leaked, store, fewshot = leaked_set()
    allq = None
    out = []
    for sysname, (folder, halve) in SYSTEMS.items():
        e = load_exp(folder)
        x = load_exec(folder)
        qs = sorted(e)
        assert set(qs) == set(x), (sysname, set(qs) ^ set(x))
        allq = set(qs) if allq is None else allq
        assert allq == set(qs)
        for q in qs:
            tin, tout = e[q]["total_input_tokens"], e[q]["total_generated_tokens"]
            if halve:
                assert tin % 2 == 0 and tout % 2 == 0, (sysname, q)
                pin, pout = tin // 2, tout // 2
            else:
                pin, pout = tin, tout
            out.append(dict(
                qid=q, system=sysname, plan_input_tokens=pin, plan_output_tokens=pout,
                halved=halve, clean=q not in leaked,
                logged_total_input_tokens=tin, logged_total_generated_tokens=tout,
                exec_input_tokens=x[q]["sent"], exec_output_tokens=x[q]["recv"],
                exec_api_calls=x[q]["calls"], exec_steps=x[q]["steps"],
                elapsed_seconds=round(e[q]["elapsed_seconds"], 3),
            ))
    n_leaked = len(leaked & allq)
    print(f"scenarios={len(allq)} leaked={n_leaked} clean={len(allq) - n_leaked} "
          f"(store={len(store)}, fewshot={len(fewshot)}, overlap={sorted(store & fewshot)})")
    assert len(allq) == 141 and n_leaked == 43 and len(allq) - n_leaked == 98
    out.sort(key=lambda r: (r["qid"], r["system"]))
    with open(os.path.join(OUT, "plan_tokens_per_run.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader(); w.writerows(out)
    for sysname in SYSTEMS:
        rs = [r for r in out if r["system"] == sysname]
        m = lambda k: sum(r[k] for r in rs) / len(rs)
        print(f"{sysname}: n={len(rs)} plan_in={m('plan_input_tokens'):.1f} "
              f"plan_out={m('plan_output_tokens'):.1f} exec_in(k)={m('exec_input_tokens')/1000:.2f} "
              f"exec_out={m('exec_output_tokens'):.1f}")
    for r in parity_table():
        print(r)


if __name__ == "__main__":
    main()
