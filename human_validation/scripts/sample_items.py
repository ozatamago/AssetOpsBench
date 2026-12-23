"""Sample the items for the human validation of the staged FMA labels.

H1: 40 trajectories (first structural break, labeled blind).
H2: 70 LLM flags, 10 per stage (precision).
Pilot: 5 trajectories and 7 flags (1 per stage), disjoint from H1 and H2.

The LLM labels for H1 are written to keys/, which must not be given to annotators.

Usage:
  python3 sample_items.py --track1 <path to track1_result> --out <human_validation dir>
"""

import argparse
import csv
import json
import os
import random
import re
from collections import Counter, defaultdict

RUN = "[ReAct_CD][oracle_verify_recovery]Model_16"
SEED = 20261223
H2_PER_STAGE = 10
STAGES = [
    "node_fma",
    "handoff_payload",
    "handoff_usage",
    "verifier_miss",
    "aggregation_loss",
    "diagnosis_to_recovery",
    "recovery_execution",
]
# Same priority as build_new_fma_row.py (used for the paper's Table 4).
FLAG_PRIORITY = {"1.1": 10, "1.6": 20, "2.4": 30, "2.5": 40, "2.6": 50, "3.1": 60, "3.2": 70,
                 "3.3": 80, "3.4": 90, "3.5": 100, "3.6": 110, "4.1": 120, "4.2": 130, "4.3": 140}


def subject_node(subject):
    """'S2<-prev' -> 'S2'; 'V_S1' -> 'V_S1'."""
    return subject.split("<-")[0].strip()


def paper_key(subject):
    s = subject_node(subject)
    for i, p in enumerate([r"S(\d+)", r"V_S(\d+)", r"R_S(\d+)"]):
        m = re.fullmatch(p, s)
        if m:
            return (i, int(m.group(1)))
    return (999, 999999)


def paper_first_break(fbl):
    """The rule of build_new_fma_row.py: first stage in STAGES order that has a flag."""
    for st in STAGES:
        fl = fbl.get(st) or []
        if fl:
            b = sorted(fl, key=lambda x: (paper_key(x.get("subject", "")),
                                          FLAG_PRIORITY.get(str(x.get("flag")), 9999),
                                          str(x.get("flag"))))[0]
            return st, subject_node(b.get("subject", "")), str(b.get("flag"))
    return "none", "none", "none"


def chrono_first_flag(fbl, node_order):
    """Earliest node in execution order that has any flag (alternative LLM rule)."""
    # Within one node, the cause comes first: missing input, ignored input, then the node's own failure.
    within = ["handoff_payload", "handoff_usage", "node_fma", "verifier_miss", "aggregation_loss",
              "diagnosis_to_recovery", "recovery_execution"]
    best = None
    for st in STAGES:
        st_i = within.index(st)
        for f in fbl.get(st) or []:
            n = subject_node(f.get("subject", ""))
            pos = node_order.index(n) if n in node_order else 999
            key = (pos, st_i)
            if best is None or key < best[0]:
                best = (key, st, n, str(f.get("flag")))
    if best is None:
        return "none", "none", "none"
    return best[1], best[2], best[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track1", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rep_dir = os.path.join(a.track1, "trajefm_outputs_new", "fma_report", RUN)
    traj_dir = os.path.join(a.track1, "trajectory", RUN)
    rng = random.Random(SEED)

    trajs, flags = {}, []
    for fn in sorted(os.listdir(rep_dir)):
        if not fn.startswith("fma_flags_Q"):
            continue
        rep = json.load(open(os.path.join(rep_dir, fn)))
        qid = str(rep["qid"])
        tj = json.load(open(os.path.join(traj_dir, f"Q_{qid}_trajectory.json")))
        order = [n["node_id"] for n in tj["trajectory"]]
        fbl = rep["flags_by_layer"]
        p = paper_first_break(fbl)
        c = chrono_first_flag(fbl, order)
        first_s = p[1] if p[1].startswith("S") else "other"
        trajs[qid] = dict(qid=qid, nodes=" ".join(order), n_flags=rep["flag_count"],
                          paper_stage=p[0], paper_node=p[1], paper_mode=p[2],
                          chrono_stage=c[0], chrono_node=c[1], chrono_mode=c[2],
                          stratum=(p[0] if p[0] != "node_fma" else "node_fma_" + first_s))
        for st in STAGES:
            for i, f in enumerate(fbl.get(st) or []):
                flags.append(dict(flag_id=f"Q{qid}-{st}-{i}", qid=qid, stage=st,
                                  subject=f.get("subject", ""), mode=str(f.get("flag")),
                                  reason=f.get("reason", ""),
                                  evidence_refs=";".join(f.get("evidence_refs") or [])))

    # The paper's Table 4 counts, as a check of the rule.
    print("paper first-break stage:", Counter(t["paper_stage"] for t in trajs.values()))
    print("strata:", Counter(t["stratum"] for t in trajs.values()))

    # H1: all trajectories whose first break is not node_fma, the rest stratified by node.
    qids = sorted(trajs, key=lambda q: int(q))
    rare = [q for q in qids if not trajs[q]["stratum"].startswith("node_fma")]
    common = defaultdict(list)
    for q in qids:
        if trajs[q]["stratum"].startswith("node_fma"):
            common[trajs[q]["stratum"]].append(q)
    n_rest = 40 - len(rare)
    total = sum(len(v) for v in common.values())
    alloc = {k: max(1, round(n_rest * len(v) / total)) for k, v in common.items()}
    while sum(alloc.values()) > n_rest:
        alloc[max(alloc, key=alloc.get)] -= 1
    while sum(alloc.values()) < n_rest:
        alloc[max(alloc, key=lambda k: len(common[k]))] += 1
    h1 = list(rare)
    for k in sorted(common):
        h1 += rng.sample(common[k], alloc[k])
    rng.shuffle(h1)
    print("H1 allocation:", alloc, "rare:", len(rare))

    rest = [q for q in qids if q not in h1]
    pilot_traj = rng.sample(rest, 5)

    # H2: 10 flags per stage, simple random sample; pilot: 1 per stage from the remaining flags.
    h2, pilot_flags = [], []
    for st in STAGES:
        pool = [f for f in flags if f["stage"] == st and f["qid"] not in pilot_traj]
        pick = rng.sample(pool, H2_PER_STAGE)
        h2 += pick
        # Pilot flags come from trajectories outside H1, so the pilot does not reveal H1 items.
        left = [f for f in pool if f not in pick and f["qid"] not in h1]
        pilot_flags += rng.sample(left, 1)
    rng.shuffle(h2)

    os.makedirs(os.path.join(a.out, "sample"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "keys"), exist_ok=True)

    def write(path, rows, cols):
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    write(os.path.join(a.out, "sample", "h1_items.csv"),
          [dict(item=i + 1, qid=q, nodes=trajs[q]["nodes"]) for i, q in enumerate(h1)],
          ["item", "qid", "nodes"])
    write(os.path.join(a.out, "sample", "pilot_traj_items.csv"),
          [dict(item=f"P{i + 1}", qid=q, nodes=trajs[q]["nodes"]) for i, q in enumerate(pilot_traj)],
          ["item", "qid", "nodes"])
    fcols = ["item", "flag_id", "qid", "stage", "subject", "mode", "reason", "evidence_refs"]
    write(os.path.join(a.out, "sample", "h2_items.csv"),
          [dict(f, item=i + 1) for i, f in enumerate(h2)], fcols)
    write(os.path.join(a.out, "sample", "pilot_flag_items.csv"),
          [dict(f, item=f"P{i + 1}") for i, f in enumerate(pilot_flags)], fcols)
    write(os.path.join(a.out, "keys", "llm_first_break_all.csv"),
          [trajs[q] for q in qids],
          ["qid", "nodes", "n_flags", "stratum", "paper_stage", "paper_node", "paper_mode",
           "chrono_stage", "chrono_node", "chrono_mode"])
    write(os.path.join(a.out, "keys", "all_flags.csv"), flags, fcols[1:])
    write(os.path.join(a.out, "keys", "strata_counts.csv"),
          [dict(stratum=k, n_population=v, n_h1=sum(trajs[q]["stratum"] == k for q in h1))
           for k, v in sorted(Counter(t["stratum"] for t in trajs.values()).items())],
          ["stratum", "n_population", "n_h1"])
    print("H1", len(h1), "pilot traj", len(pilot_traj), "H2", len(h2), "pilot flags", len(pilot_flags))
    print("H2 trajectories:", len({f['qid'] for f in h2}))


if __name__ == "__main__":
    main()
