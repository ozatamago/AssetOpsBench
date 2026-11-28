"""Judge stability (PP1B W1, oe9W W4): evaluation_agent (gpt-5-mini) run three times on the same outputs.

Pass 1 = results/judge/judge_gpt5mini_evalagent_{paper,rebuttal}.jsonl; passes 2-3 = *_pass{2,3}.jsonl (scripts/judge/run_gpt5mini_evalagent_rep.sh).
Reports, for task_completion: SPIN − BASE per pass and for the majority of 3 (95% paired bootstrap, 10,000, seed
20261125), share of items with the same verdict in all 3 passes, mean pairwise agreement, Fleiss kappa, and how
many items the majority verdict changes compared with pass 1. Writes judge_passes_summary.txt.
"""
import json, statistics as st
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reproduce_tables as G  # boot(), held_out_98(), JUDGE

def load(f):
    E = {}
    for l in open(f):
        r = json.loads(l)
        if r.get("eval"):
            E[(r["system"], r["qid"])] = int(bool(r["eval"]["task_completion"]))
    return E

out = []
p = out.append
sets = [("Paper runs (Llama-4-Maverick)", "paper", "BASE", "SPIN-a"),
        ("Reruns (DeepSeek V4.1 Flash, run 1)", "rebuttal", "BASE-ds", "SPIN-ds")]
for name, tag, b, s in sets:
    P = [load(f"{G.JUDGE}/judge_gpt5mini_evalagent_{tag}.jsonl")] + [load(f"{G.JUDGE}/judge_gpt5mini_evalagent_{tag}_pass{k}.jsonl") for k in (2, 3)]
    keys = sorted(set(P[0]) & set(P[1]) & set(P[2]))
    maj = {k: int(sum(x[k] for x in P) >= 2) for k in keys}
    p(f"== {name}: {len(keys)} items judged in all 3 passes (parsed per pass: {[len(x) for x in P]})")
    for lab, sub in [("all", None), ("held-out 98", G.held_out_98())]:
        qs = sorted({q for (sy, q) in keys if sy == b} & {q for (sy, q) in keys if sy == s})
        if sub: qs = [q for q in qs if q in sub]
        for nm, V in [("pass 1", P[0]), ("pass 2", P[1]), ("pass 3", P[2]), ("majority of 3", maj)]:
            d = [V[(s, q)] - V[(b, q)] for q in qs]; lo, hi = G.boot(d)
            rb = st.mean(V[(b, q)] for q in qs); rs = st.mean(V[(s, q)] for q in qs)
            p(f"  [{lab} n={len(qs)}] {nm:<14} {b} {rb:.3f}  {s} {rs:.3f}  SPIN − BASE {st.mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]")
    same3 = sum(len({x[k] for x in P}) == 1 for k in keys) / len(keys)
    pair = st.mean(sum(P[i][k] == P[j][k] for k in keys) / len(keys) for i, j in [(0, 1), (0, 2), (1, 2)])
    # Fleiss kappa, 3 raters, 2 categories
    n = 3; pj = sum(sum(x[k] for x in P) for k in keys) / (n * len(keys))
    Pi = [(sum(x[k] for x in P) ** 2 + (n - sum(x[k] for x in P)) ** 2 - n) / (n * (n - 1)) for k in keys]
    Pbar = st.mean(Pi); Pe = pj ** 2 + (1 - pj) ** 2; kappa = (Pbar - Pe) / (1 - Pe)
    flips = sum(maj[k] != P[0][k] for k in keys)
    p(f"  same verdict in all 3 passes: {same3:.1%}; mean pairwise agreement {pair:.1%}; Fleiss kappa {kappa:.2f}")
    p(f"  majority differs from pass 1 on {flips} of {len(keys)} items")
os.makedirs(os.path.join(G.RES, "derived"), exist_ok=True)
open(os.path.join(G.RES, "derived", "judge_passes_summary.txt"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
