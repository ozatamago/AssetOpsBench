#!/usr/bin/env python3
"""A1 step 5: SPIN-a minus BASE, paired by scenario, with scenario-level paired
bootstrap 95% percentile intervals (10,000 resamples, fixed seed).
Input: plan_tokens_per_run.csv (from build_plan_tokens.py).  Output: comparison.csv
"""
import csv
import os

import numpy as np

OUT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "derived"))
SEED = 20261125
B = 10_000

rows = list(csv.DictReader(open(os.path.join(OUT, "plan_tokens_per_run.csv"))))
by = {}
for r in rows:
    by.setdefault(r["system"], {})[int(r["qid"])] = r
qids = sorted(by["SPIN-a"])
assert qids == sorted(by["BASE"]) and len(qids) == 141
clean = np.array([by["SPIN-a"][q]["clean"] == "True" for q in qids])
assert clean.sum() == 98


def col(sysname, key):
    return np.array([float(by[sysname][q][key]) for q in qids])


def both(key_a, key_b=None):
    return col("SPIN-a", key_a), col("BASE", key_b or key_a)


QUANT = []
a_pi, b_pi = both("plan_input_tokens")
a_ei, b_ei = both("exec_input_tokens")
a_po, b_po = both("plan_output_tokens")
a_eo, b_eo = both("exec_output_tokens")
a_li, b_li = both("logged_total_input_tokens")  # sensitivity: SPIN-a not halved
QUANT += [
    ("input", "plan-time input tokens", a_pi, b_pi),
    ("input", "executor input tokens (tokens_sent)", a_ei, b_ei),
    ("input", "plan-time + executor input tokens", a_pi + a_ei, b_pi + b_ei),
    ("output", "plan-time output tokens", a_po, b_po),
    ("output", "executor output tokens (tokens_received)", a_eo, b_eo),
    ("output", "plan-time + executor output tokens", a_po + a_eo, b_po + b_eo),
    ("sensitivity", "input total if SPIN-a plan tokens NOT halved", a_li + a_ei, b_pi + b_ei),
]


def boot(diff, rng):
    n = len(diff)
    idx = rng.integers(0, n, size=(B, n))
    means = diff[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


out = []
for subset, mask in (("all141", np.ones(141, bool)), ("clean98", clean)):
    for kind, name, a, b in QUANT:
        rng = np.random.default_rng(SEED)  # same resamples for every quantity within a subset
        d = (a - b)[mask]
        lo, hi = boot(d, rng)
        out.append(dict(
            subset=subset, kind=kind, quantity=name, n=int(mask.sum()),
            mean_SPIN_a=round(a[mask].mean(), 1), mean_BASE=round(b[mask].mean(), 1),
            diff=round(d.mean(), 1), ci_lo=round(lo, 1), ci_hi=round(hi, 1),
            rel_change_pct=round(100 * d.mean() / b[mask].mean(), 1),
            n_scen_SPIN_lower=int((d < 0).sum()), n_scen_SPIN_higher=int((d > 0).sum()),
        ))

with open(os.path.join(OUT, "comparison.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
    w.writeheader(); w.writerows(out)
for r in out:
    print(f"{r['subset']:8s} {r['quantity']:48s} SPIN-a={r['mean_SPIN_a']:>10} BASE={r['mean_BASE']:>10} "
          f"diff={r['diff']:>10} [{r['ci_lo']}, {r['ci_hi']}] ({r['rel_change_pct']}%) "
          f"lower/higher={r['n_scen_SPIN_lower']}/{r['n_scen_SPIN_higher']}")

# Check against the paper (Table 1 means, Table 2 executor-token differences, in k)
print("\nCheck vs paper: Table1 exec tokens BASE 140.4k, SPIN-a 85.5k; "
      "Table2 diff -54.9 [-73.3,-37.9] (141), -47.0 [-67.9,-27.1] (98)")
for r in out:
    if r["quantity"].startswith("executor input"):
        print(f"  {r['subset']}: BASE {r['mean_BASE']/1000:.1f}k SPIN-a {r['mean_SPIN_a']/1000:.1f}k "
              f"diff {r['diff']/1000:.1f}k [{r['ci_lo']/1000:.1f}, {r['ci_hi']/1000:.1f}]")
st_a, st_b = both("exec_steps")
print(f"  steps: SPIN-a {st_a.mean():.2f} BASE {st_b.mean():.2f} (paper 2.43 / 4.17)")
