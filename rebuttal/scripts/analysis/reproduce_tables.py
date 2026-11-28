"""Recompute every number in the tables of our ARR author response from the saved logs.

No LLM or API calls: correctness values are read from the saved judge outputs (results/judge/*.jsonl),
and every other value from the saved run logs (results/runs/) and the paper's runs already in this
repository (benchmark/cods_track1/track1_result/). Statistics: paired differences per scenario,
95% percentile bootstrap with scenarios as units (10,000 resamples, seed 20261125).

Usage (from the repository root, after `tar -xJf rebuttal/results/runs/trajectory.tar.xz -C rebuttal/results/runs`):
    python3 rebuttal/scripts/analysis/reproduce_tables.py            # all items
    python3 rebuttal/scripts/analysis/reproduce_tables.py PP1B-W1    # one item (see ITEMS at the end)
"""
import collections
import glob
import json
import os
import random
import re
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("ASSETOPSBENCH_ROOT", os.path.normpath(os.path.join(HERE, "..", "..", "..")))
RES = os.environ.get("REBUTTAL_RESULTS", os.path.normpath(os.path.join(HERE, "..", "..", "results")))
RUNS, JUDGE = os.path.join(RES, "runs"), os.path.join(RES, "judge")
PAPER = os.path.join(REPO, "benchmark/cods_track1/track1_result")
sys.path.insert(0, REPO)
import make_table_2 as m  # noqa: E402  (the paper's metric functions)

SEED, NBOOT = 20261125, 10000


def boot(d):
    rng = random.Random(SEED)
    n = len(d)
    ms = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(NBOOT))
    return ms[int(0.025 * NBOOT)], ms[int(0.975 * NBOOT) - 1]


def fmt(d, nd=2):
    lo, hi = boot(d)
    return f"{st.mean(d):+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"


# ---------- scenario sets ----------
def held_out_98():
    """Scenarios in neither the retrieval store (39 IDs, entrypoint_spin.sh line 73) nor the prompt examples (1-7)."""
    line = open(os.path.join(REPO, "benchmark/cods_track1/entrypoint_spin.sh")).read().splitlines()[72]
    store = {int(x) for x in re.search(r'--utterance_ids "([0-9,]+)"', line).group(1).split(",")}
    assert len(store) == 39
    ids = {int(json.loads(l)["id"]) for l in open(os.path.join(REPO, "scenarios/all_utterance.jsonl")) if l.strip()}
    held = ids - store - set(range(1, 8))
    return held


# ---------- run logs ----------
def load_run(tag, root=None):
    """Per scenario: steps, tool calls executed (minus tool-cache hits), input tokens, self-review, capped."""
    root = root or RUNS
    capped, hits = set(), collections.Counter()
    ev = f"{root}/llm_calls/{tag}.jsonl.events"
    if os.path.exists(ev):
        for line in open(ev):
            e = json.loads(line)
            if e["event"] == "scenario_cap":
                capped.add(int(e["qid"]))
    tc = f"{root}/llm_calls/{tag}.toolcache.jsonl"
    if os.path.exists(tc):
        for line in open(tc):
            e = json.loads(line)
            if e["event"] == "hit":
                hits[int(e["qid"])] += 1
    out = {}
    for f in glob.glob(glob.escape(f"{root}/exp/[{tag}]Model_16") + "/*"):
        d = json.load(open(f))
        q = int(d["qid"])
        tf = f"{root}/trajectory/[{tag}]Model_16/Q_{q}_trajectory.json"
        if not os.path.exists(tf):
            continue
        tr = json.load(open(tf)).get("trajectory", []) or []
        sts = [m.extract_status_from_task(t) for t in tr]
        ex = sum(m.extract_model_stats(t)[0] for t in tr)
        pl = d["total_input_tokens"]
        out[q] = {"steps": len(tr), "tools": sum(m.count_tool_calls(t) for t in tr) - hits[q],
                  "plan_k": pl / 1e3, "total_k": (ex + pl) / 1e3,
                  "acc": (sum(s == "Accomplished" for s in sts) / len(sts)) if sts else 0.0,
                  "statuses": sts, "capped": q in capped,
                  "outputs": " ".join(str(s.get("response", "")) for s in tr)}
    return out


def cache_lookups(tag):
    c = collections.Counter(json.loads(l)["event"] for l in open(f"{RUNS}/llm_calls/{tag}.toolcache.jsonl"))
    return c["hit"], c["hit"] + c["miss"]


def paper_statuses(folder):
    out = {}
    for f in glob.glob(glob.escape(f"{PAPER}/trajectory/{folder}") + "/Q_*_trajectory.json"):
        q = int(os.path.basename(f).split("_")[1])
        tr = json.load(open(f)).get("trajectory", []) or []
        out[q] = [m.extract_status_from_task(t) for t in tr]
    return out


def rate(sts):
    return (sum(s == "Accomplished" for s in sts) / len(sts)) if sts else 0.0


# ---------- judge outputs ----------
def load_judge(fname, capped_runs=None):
    """evaluation_agent task_completion (1/0) per (system, qid). Capped rebuttal scenarios count as 0."""
    J = collections.defaultdict(dict)
    for l in open(os.path.join(JUDGE, fname)):
        r = json.loads(l)
        if r.get("eval"):
            J[r["system"]][r["qid"]] = int(bool(r["eval"]["task_completion"]))
    for tag, run in (capped_runs or {}).items():
        for q, v in run.items():
            if v["capped"]:
                J[tag][q] = 0
    return J


def diff(A, B, qs=None):
    """B − A over shared scenarios (optionally restricted to qs)."""
    keys = sorted(set(A) & set(B))
    if qs is not None:
        keys = [q for q in keys if q in qs]
    return [B[q] - A[q] for q in keys]


def col(run, k):
    return {q: v[k] for q, v in run.items()}


def pooled(r1, r2):
    return {q: (r1[q] + r2[q]) / 2 for q in set(r1) & set(r2)}


# ---------- items ----------
_cache = {}


def R(tag):
    if tag not in _cache:
        _cache[tag] = load_run(tag)
    return _cache[tag]


def cost_row(a, b, label, keys=("steps", "tools", "total_k")):
    cells = []
    for k in keys:
        d = diff(col(R(a), k), col(R(b), k))
        cells.append(fmt(d, 0 if k == "total_k" else 2))
    print(f"  {label:<55} " + " | ".join(cells))


def general():
    print("General response, re-judging stability: python3 rebuttal/scripts/analysis/summarize_judge_passes.py")


def pp1b_w1():
    print("PP1B W1, re-judging results (SPIN − BASE): self-review | correctness")
    pb, ps = paper_statuses("[BASE]Model_16"), paper_statuses("[SPIN]Model_16")
    sr = diff({q: rate(v) for q, v in pb.items()}, {q: rate(v) for q, v in ps.items()})
    P = load_judge("judge_gpt5mini_evalagent_paper.jsonl")
    print(f"  Paper runs (Llama-4-Maverick)        {fmt(sr, 3)} | {fmt(diff(P['BASE'], P['SPIN-a']), 3)}")
    runs = {t: R(t) for t in ("BASE-ds", "SPIN-ds", "BASE-ds-r2", "SPIN-ds-r2")}
    J1 = load_judge("judge_gpt5mini_evalagent_rebuttal.jsonl", {t: runs[t] for t in ("BASE-ds", "SPIN-ds")})
    J2 = load_judge("judge_gpt5mini_evalagent_r2.jsonl", {t: runs[t] for t in ("BASE-ds-r2", "SPIN-ds-r2")})
    srp = diff(pooled(col(runs["BASE-ds"], "acc"), col(runs["BASE-ds-r2"], "acc")),
               pooled(col(runs["SPIN-ds"], "acc"), col(runs["SPIN-ds-r2"], "acc")))
    tkp = diff(pooled(J1["BASE-ds"], J2["BASE-ds-r2"]), pooled(J1["SPIN-ds"], J2["SPIN-ds-r2"]))
    print(f"  Reruns (DeepSeek, two-run mean)      {fmt(srp, 3)} | {fmt(tkp, 3)}")
    print("PP1B W1, prefix truncation and correctness (DeepSeek, run 1)")
    N = load_judge("judge_gpt5mini_evalagent_notrunc.jsonl", {"SPIN-notrunc-ds": R("SPIN-notrunc-ds")})
    print(f"  SPIN − BASE                          {fmt(diff(J1['BASE-ds'], J1['SPIN-ds']), 3)}")
    print(f"  SPIN − SPIN without truncation       {fmt(diff(N['SPIN-notrunc-ds'], J1['SPIN-ds']), 3)}")
    print(f"  SPIN without truncation − BASE       {fmt(diff(J1['BASE-ds'], N['SPIN-notrunc-ds']), 3)}")
    pat = re.compile(r"(/[\w./-]+\.(json|csv|pkl|parquet|txt))")
    b = R("BASE-ds")
    print(f"PP1B W1, outputs that point to a file (BASE, DeepSeek run 1): "
          f"{sum(bool(pat.search(v['outputs'])) for v in b.values())} of {len(b)}")


def pp1b_w2():
    print("PP1B W2, cost reduction (SPIN − BASE, DeepSeek): steps | tool calls | total input tokens (k)")
    cells = []
    for k in ("steps", "tools", "total_k"):
        d = diff(pooled(col(R("BASE-ds"), k), col(R("BASE-ds-r2"), k)), pooled(col(R("SPIN-ds"), k), col(R("SPIN-ds-r2"), k)))
        cells.append(fmt(d, 0 if k == "total_k" else 2))
    print(f"  {'No context (two-run mean)':<55} " + " | ".join(cells))
    cost_row("BASE-ctx-ds", "SPIN-ctx-ds", "In both systems, each executor receives earlier outputs")
    print("PP1B W2, length-matched self-review: gain | reproduced by cut BASE | residual | share")
    pb, ps = paper_statuses("[BASE]Model_16"), paper_statuses("[SPIN]Model_16")
    qs = sorted(set(pb) & set(ps))
    tot = [rate(ps[q]) - rate(pb[q]) for q in qs]
    cut = [rate(pb[q][:len(ps[q])]) - rate(pb[q]) for q in qs]
    res = [rate(ps[q]) - rate(pb[q][:len(ps[q])]) for q in qs]
    print(f"  Paper runs (Llama)  {st.mean(tot):+.3f} | {fmt(cut, 3)} | {fmt(res, 3)} | {st.mean(cut) / st.mean(tot):.0%}")
    T, C, S = {}, {}, {}
    for b, s in (("BASE-ds", "SPIN-ds"), ("BASE-ds-r2", "SPIN-ds-r2")):
        B, Sp = R(b), R(s)
        for q in set(B) & set(Sp):
            sb, ss = B[q]["statuses"], Sp[q]["statuses"]
            T.setdefault(q, []).append(rate(ss) - rate(sb))
            C.setdefault(q, []).append(rate(sb[:len(ss)]) - rate(sb))
            S.setdefault(q, []).append(rate(ss) - rate(sb[:len(ss)]))
    qs = sorted(q for q in T if len(T[q]) == 2)
    tot, cut, res = ([st.mean(X[q]) for q in qs] for X in (T, C, S))
    print(f"  DeepSeek (two-run mean)  {st.mean(tot):+.3f} | {fmt(cut, 3)} | {fmt(res, 3)} | {st.mean(cut) / st.mean(tot):.0%}")


def ezgk_w1():
    print("eZGk W1 / oe9W W1, minimal-plan baseline (DeepSeek, run 1): steps | tool calls | total input tokens (k)")
    cost_row("BASE-ds", "BASE-min-ds", "BASE-min − BASE")
    cost_row("BASE-min-ds", "SPIN-ds", "SPIN − BASE-min")
    for k, name in (("steps", "steps"), ("tools", "tool calls")):
        a = st.mean(diff(col(R("BASE-ds"), k), col(R("BASE-min-ds"), k)))
        b = st.mean(diff(col(R("BASE-ds"), k), col(R("SPIN-ds"), k)))
        print(f"  share of SPIN's {name} reduction obtained by BASE-min: {a / b:.0%}")
    print("eZGk W1 / oe9W W2, one-component ablations (SPIN − SPIN without the component, DeepSeek, run 1)")
    for tag, name in (("SPIN-notrunc-ds", "Prefix truncation"), ("SPIN-nomin-ds", "Minimal-plan instruction"),
                      ("SPIN-nosim-ds", "Simulator")):
        cost_row(tag, "SPIN-ds", name)
    print(f"  plan-time input tokens (k), SPIN without simulator − SPIN: "
          f"{fmt(diff(col(R('SPIN-ds'), 'plan_k'), col(R('SPIN-nosim-ds'), 'plan_k')), 1)}")


def ezgk_w3():
    held = held_out_98()
    print(f"eZGk W3, all 141 vs held-out 98 (SPIN − BASE, DeepSeek, run 1); held-out set size {len(held)}")
    b, s = R("BASE-ds"), R("SPIN-ds")
    J = load_judge("judge_gpt5mini_evalagent_rebuttal.jsonl", {"BASE-ds": b, "SPIN-ds": s})
    for k, name in (("tools", "Tool calls"), ("acc", "Self-review")):
        print(f"  {name:<12} {fmt(diff(col(b, k), col(s, k)))} | {fmt(diff(col(b, k), col(s, k), held))}")
    print(f"  {'Correctness':<12} {fmt(diff(J['BASE-ds'], J['SPIN-ds']))} | {fmt(diff(J['BASE-ds'], J['SPIN-ds'], held))}")


def ezgk_w4():
    print("eZGk W4, baseline with context sharing or cache (DeepSeek, run 1)")
    cost_row("BASE-ctx-ds", "SPIN-ds", "SPIN − BASE (with context sharing)")
    cost_row("BASE-cache-ds", "SPIN-ds", "SPIN − BASE (with cache)")
    h, n = cache_lookups("BASE-cache-ds")
    print(f"  cache served {h} of {n} lookups ({h / n:.1%})")


def ezgk_c1_c2():
    print("eZGk C1: python3 rebuttal/scripts/analysis/build_verdicts.py   (critic verdicts of the paper's SPIN runs)")
    print("eZGk C2: python3 rebuttal/scripts/analysis/build_plan_tokens.py && python3 rebuttal/scripts/analysis/compare_bootstrap.py")
    print("eZGk C2, logger check (SPIN on DeepSeek, scenarios 1-3): logged plan-time input tokens / API-reported")
    plan = ("track1_planning.py:generate_steps", "simulator_agent.py:run", "critic_agent.py:evaluate")
    for tag, logger in (("SPIN-ds-logger0", "original logger"), ("SPIN-ds", "fixed logger")):
        api = collections.Counter()
        for l in open(f"{RUNS}/llm_calls/{tag}.jsonl"):
            r = json.loads(l)
            if r["qid"] in ("1", "2", "3") and r["caller"] in plan:
                api[r["qid"]] += r["prompt_tokens"]
        for q in ("1", "2", "3"):
            d = json.load(open(f"{RUNS}/exp/[{tag}]Model_16/Model_16_Q_{q}_time_token.txt"))
            print(f"  {logger:<16} scenario {q}: {d['total_input_tokens']} / {api[q]} = {d['total_input_tokens'] / api[q]:.2f}")


def oe9w_w2():
    print("oe9W W2, correctness of the paper's ablations (paper runs)")
    P = load_judge("judge_gpt5mini_evalagent_paper.jsonl")
    A = load_judge("judge_gpt5mini_evalagent_paper_ablations.jsonl")
    for t, name in (("SPIN-Sim", "Simulator (SPIN − SPIN−Sim)"), ("SPIN-Critic", "Critic (SPIN − SPIN−Critic)")):
        print(f"  {name:<30} {fmt(diff(A[t], P['SPIN-a']), 3)}")


def oe9w_w3():
    print("oe9W W3, two runs (SPIN − BASE, DeepSeek): steps | tool calls | total input tokens (k) | self-review")
    for b, s, lab in (("BASE-ds", "SPIN-ds", "run 1"), ("BASE-ds-r2", "SPIN-ds-r2", "run 2")):
        cells = [fmt(diff(col(R(b), k), col(R(s), k)), {"total_k": 0, "acc": 3}.get(k, 2))
                 for k in ("steps", "tools", "total_k", "acc")]
        print(f"  SPIN − BASE ({lab})  " + " | ".join(cells))


def oe9w_q1():
    print("oe9W Q1, BASE-min with context sharing or cache (DeepSeek, run 1)")
    cost_row("BASE-min-ctx-ds", "SPIN-ds", "SPIN − BASE-min (with context sharing)")
    cost_row("BASE-min-cache-ds", "SPIN-ds", "SPIN − BASE-min (with cache)")
    h, n = cache_lookups("BASE-min-cache-ds")
    print(f"  cache served {h} of {n} lookups ({h / n:.1%})")


ITEMS = {"General": general, "PP1B-W1": pp1b_w1, "PP1B-W2": pp1b_w2, "eZGk-W1": ezgk_w1, "eZGk-W3": ezgk_w3,
         "eZGk-W4": ezgk_w4, "eZGk-C1-C2": ezgk_c1_c2, "oe9W-W2": oe9w_w2, "oe9W-W3": oe9w_w3, "oe9W-Q1": oe9w_q1}

if __name__ == "__main__":
    for name in (sys.argv[1:] or ITEMS):
        print(f"\n===== {name} =====")
        ITEMS[name]()
