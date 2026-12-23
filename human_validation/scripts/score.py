"""Score the human labels: human-human agreement, and LLM vs the adjudicated reference.

Usage:
  python3 score.py --a DIR_A --b DIR_B [--ref DIR_ADJ] --keys ../keys

Each DIR holds answer_sheet_2_H1.xlsx and answer_sheet_3_H2.xlsx.
--a/--b: the two annotators' sheets as first submitted (human-human agreement).
--ref:   the adjudicated sheets (same format). If omitted, only human-human agreement is reported.
cannot_tell, CANNOT_TELL and unresolved are excluded from agreement and kappa; their counts are printed.
"""

import argparse
import csv
import math
import os
import random
from collections import Counter, defaultdict

from openpyxl import load_workbook

B = 2000
SEED = 20261223


ABSTAIN = {"cannot_tell", "CANNOT_TELL", "unresolved"}
FILES = {"H1": "answer_sheet_2_H1.xlsx", "H2": "answer_sheet_3_H2.xlsx"}


def sheet_rows(d, name):
    ws = load_workbook(os.path.join(d, FILES[name]), data_only=True)[name]
    rows = list(ws.iter_rows(values_only=True))
    head = [str(h) for h in rows[0]]
    return [dict(zip(head, r)) for r in rows[1:] if r[0] is not None]


def code(x):
    """'1.1 Disobey ...' -> '1.1'; None -> None."""
    if x is None or str(x).strip() == "":
        return None
    return str(x).split(" ", 1)[0].strip()


def valid(pairs):
    return [(x, y) for x, y in pairs if x is not None and y is not None
            and x not in ABSTAIN and y not in ABSTAIN]


def kappa(pairs):
    pairs = valid(pairs)
    n = len(pairs)
    if n == 0:
        return float("nan"), 0
    po = sum(x == y for x, y in pairs) / n
    ca, cb = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n ** 2
    return ((po - pe) / (1 - pe) if pe < 1 else float("nan")), n


def agree(pairs):
    pairs = valid(pairs)
    return (sum(x == y for x, y in pairs) / len(pairs) if pairs else float("nan")), len(pairs)


def boot(pairs, stat, clusters=None):
    """Bootstrap CI; with clusters (one id per pair), resample whole clusters (trajectories)."""
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for i, p in enumerate(pairs):
        groups[clusters[i] if clusters else i].append(p)
    ids = list(groups)
    vals = []
    for _ in range(B):
        s = [p for _ in ids for p in groups[ids[rng.randrange(len(ids))]]]
        v = stat(s)[0]
        if not math.isnan(v):
            vals.append(v)
    vals.sort()
    if not vals:
        return float("nan"), float("nan")
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def line(label, pairs, clusters=None):
    a, n = agree(pairs)
    k, _ = kappa(pairs)
    alo, ahi = boot(pairs, agree, clusters)
    klo, khi = boot(pairs, kappa, clusters)
    ab = sum(x in ABSTAIN or y in ABSTAIN for x, y in pairs)
    print(f"  {label:<28} n={n:3d}  agree={a:.3f} [{alo:.3f}, {ahi:.3f}]  kappa={k:.3f} [{klo:.3f}, {khi:.3f}]"
          f"  abstained={ab}")


def h1_fields(r):
    stage = r.get("first_break_stage")
    node = r.get("first_break_node")
    return dict(stage=stage, node=node, mode=code(r.get("mode")),
                major=(None if code(r.get("mode")) is None else
                       code(r.get("mode")) if code(r.get("mode")) in ("none", "unresolved")
                       else code(r.get("mode")).split(".")[0]),
                step=r.get("first_break_step"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--ref")
    ap.add_argument("--keys", required=True)
    a = ap.parse_args()

    # ---- H1 human-human
    A = {str(r["qid"]): h1_fields(r) for r in sheet_rows(a.a, "H1")}
    Bs = {str(r["qid"]): h1_fields(r) for r in sheet_rows(a.b, "H1")}
    q = sorted(set(A) & set(Bs))
    print("H1 human vs human")
    for f in ["stage", "node", "mode", "major"]:
        line(f, [(A[x][f], Bs[x][f]) for x in q])
    same_node = [x for x in q if A[x]["node"] == Bs[x]["node"]
                 and A[x]["stage"] == Bs[x]["stage"] == "node_fma" and A[x]["step"] and Bs[x]["step"]]
    ex = [int(A[x]["step"]) == int(Bs[x]["step"]) for x in same_node]
    tol = [abs(int(A[x]["step"]) - int(Bs[x]["step"])) <= 1 for x in same_node]
    if same_node:
        print(f"  step (both node_fma, same node) n={len(same_node):3d}  exact={sum(ex)/len(ex):.3f}  within 1={sum(tol)/len(tol):.3f}")

    # ---- H2 human-human
    HA = {r["flag_id"]: r for r in sheet_rows(a.a, "H2")}
    HB = {r["flag_id"]: r for r in sheet_rows(a.b, "H2")}
    f = sorted(set(HA) & set(HB))
    print("H2 human vs human")
    tr = lambda xs: [x.split("-")[0] for x in xs]  # flag_id starts with the trajectory id
    line("occurred", [(HA[x]["occurred"], HB[x]["occurred"]) for x in f], tr(f))
    both = [x for x in f if HA[x]["occurred"] == "yes" and HB[x]["occurred"] == "yes"]
    line("best_mode (both yes)", [(code(HA[x]["best_mode"]), code(HB[x]["best_mode"])) for x in both], tr(both))

    if not a.ref:
        return

    # ---- LLM vs reference
    with open(os.path.join(a.keys, "llm_first_break_all.csv")) as fh:
        K = {r["qid"]: r for r in csv.DictReader(fh)}
    R = {str(r["qid"]): h1_fields(r) for r in sheet_rows(a.ref, "H1")}
    q = sorted(R)
    print("H1 LLM vs adjudicated reference")
    for rule in ["paper", "chrono"]:
        for fld in ["stage", "node", "mode"]:
            line(f"{rule} rule: {fld}", [(K[x][f"{rule}_{fld}"], R[x][fld]) for x in q])
    # Population estimate of "first break at node_fma", weighting each H1 item by its stratum.
    with open(os.path.join(a.keys, "strata_counts.csv")) as fh:
        S = {r["stratum"]: (int(r["n_population"]), int(r["n_h1"])) for r in csv.DictReader(fh)}
    w = {x: S[K[x]["stratum"]][0] / S[K[x]["stratum"]][1] for x in q}
    dec = [x for x in q if R[x]["stage"] not in (None, "cannot_tell")]
    est = sum(w[x] * (R[x]["stage"] == "node_fma") for x in dec) / sum(w[x] for x in dec)
    print(f"  human: first break at node_fma, weighted population estimate = {est:.3f} "
          f"(paper: 0.955); cannot_tell = {len(q) - len(dec)}")
    dis = sum(K[x]["paper_node"] != K[x]["chrono_node"] or K[x]["paper_stage"] != K[x]["chrono_stage"]
              for x in K)
    print(f"  LLM paper rule vs chronological rule disagree on {dis}/{len(K)} trajectories")

    with open(os.path.join(a.keys, "all_flags.csv")) as fh:
        LM = {r["flag_id"]: r["mode"] for r in csv.DictReader(fh)}
    HR = sheet_rows(a.ref, "H2")
    print("H2 precision of LLM flags (reference = adjudicated)")
    by = defaultdict(list)
    for r in HR:
        by[r["stage"]].append(r)
    tot_k = tot_n = 0
    for st, rs in by.items():
        dec = [r for r in rs if r["occurred"] in ("yes", "no")]
        k = sum(r["occurred"] == "yes" for r in dec)
        p, lo, hi = wilson(k, len(dec))
        ct = sum(r["occurred"] == "cannot_tell" for r in rs)
        exact = [code(r["best_mode"]) == LM[r["flag_id"]] for r in dec if r["occurred"] == "yes"]
        tot_k += k
        tot_n += len(dec)
        print(f"  {st:<22} precision={p:.3f} [{lo:.3f}, {hi:.3f}]  n={len(dec)}  cannot_tell={ct}  "
              f"mode exact={sum(exact)}/{len(exact)}")
    p, lo, hi = wilson(tot_k, tot_n)
    print(f"  {'all (unweighted)':<22} precision={p:.3f} [{lo:.3f}, {hi:.3f}] (Wilson)  n={tot_n}")
    # Flags from the same trajectory are not independent: bootstrap over trajectories.
    cl = defaultdict(list)
    for r in HR:
        if r["occurred"] in ("yes", "no"):
            cl[r["flag_id"].split("-")[0]].append(r["occurred"] == "yes")
    keys_ = list(cl)
    rng = random.Random(SEED)
    vals = []
    for _ in range(B):
        smp = [cl[keys_[rng.randrange(len(keys_))]] for _ in keys_]
        n_ = sum(len(c) for c in smp)
        vals.append(sum(sum(c) for c in smp) / n_)
    vals.sort()
    print(f"  {'all, cluster bootstrap':<22} [{vals[int(0.025 * B)]:.3f}, {vals[int(0.975 * B) - 1]:.3f}] "
          f"over {len(keys_)} trajectories")
    ct = sum(r["occurred"] == "cannot_tell" for r in HR)
    lo_b = tot_k / (tot_n + ct)
    hi_b = (tot_k + ct) / (tot_n + ct)
    print(f"  bounds if every cannot_tell were no / yes: [{lo_b:.3f}, {hi_b:.3f}]")


if __name__ == "__main__":
    main()
