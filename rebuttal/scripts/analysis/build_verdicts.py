#!/usr/bin/env python3
"""A2: rebuild SPIN-a critic verdicts from the logged plan folder and summarise them.

Inputs (read-only):
  R/benchmark/cods_track1/track1_result/plan/[SPIN]Model_16/Q_<id>/Model_16_Q_<id>_{plan,valid,spiral}_<t>.txt
  R/benchmark/cods_track1/track1_result/plan/[SPIN]Model_16/Model_16_Q_<id>_plan.txt   (final plan)
  R/scenarios/all_utterance.jsonl
  R/benchmark/cods_track1/entrypoint_spin.sh (line 73: the 39 retrieval-store IDs)

Outputs (A2/):
  verdicts.csv          one row per critic verdict (286 expected)
  tables.md             Step-4 tables (pasted into summary.md)
  reconciliation.txt    paper-count check

No network, no LLM calls. Deterministic.
"""
import csv, json, os, re, collections

R = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
PLAN = os.path.join(R, "benchmark/cods_track1/track1_result/plan/[SPIN]Model_16")
OUT = os.path.join(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")), "derived")
os.makedirs(OUT, exist_ok=True)


def norm(s):
    return re.sub(r"\s+", " ", s or "").strip()


def read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


def plan_text(q, t):
    p = f"{PLAN}/Q_{q}/Model_16_Q_{q}_plan_{t}.txt"
    if not os.path.exists(p):
        return None
    s = read(p)
    return s.split("Plan:\n", 1)[1] if "Plan:\n" in s else s


def n_steps(txt):
    # Same regexes as _truncate_plan_text: count steps with all four fields.
    if txt is None:
        return None
    f = [set(re.findall(rf"^#{k}(\d+): (?:.+)$", txt, re.M)) for k in ("Task", "Agent", "Dependency", "ExpectedOutput")]
    return len(f[0] & f[1] & f[2] & f[3])


def agent1(txt):
    m = re.search(r"^#Agent1: (.+)$", txt or "", re.M)
    return m.group(1).strip() if m else ""


def category(q):
    if q < 100: return "IoT"
    if q < 200: return "Failure mode"
    if q < 300: return "Time series"
    if q < 500: return "Work order"
    return "Multi-agent"


# ---- scenario sets ----
scen = [json.loads(l) for l in open(os.path.join(R, "scenarios/all_utterance.jsonl")) if l.strip()]
all_ids = sorted(r["id"] for r in scen)
line73 = read(os.path.join(R, "benchmark/cods_track1/entrypoint_spin.sh")).splitlines()[72]
store39 = [int(x) for x in re.search(r'--utterance_ids "([0-9,]+)"', line73).group(1).split(",")]
leaked = set(range(1, 8)) | set(store39)
assert len(store39) == 39 and len(leaked & set(all_ids)) == 43, (len(store39), len(leaked))
clean = set(all_ids) - leaked
assert len(clean) == 98

# ---- verdicts ----
rows = []
for q in all_ids:
    t = 0
    while os.path.exists(f"{PLAN}/Q_{q}/Model_16_Q_{q}_valid_{t}.txt"):
        valid = "ok: True" in read(f"{PLAN}/Q_{q}/Model_16_Q_{q}_valid_{t}.txt")
        sp = f"{PLAN}/Q_{q}/Model_16_Q_{q}_spiral_{t}.txt"
        if os.path.exists(sp):
            s = read(sp)
            stop = int(re.search(r"^stop_index: (\d+)", s, re.M).group(1))
            status = re.search(r"^status: (.+)$", s, re.M).group(1).strip()
            can = re.search(r"^can_answer_now:(\w+)", s, re.M).group(1) == "True"
            trunc = s.split("truncated_plan:", 1)[1].split("\nstatus:", 1)[0]
            cur, nxt = plan_text(q, t), plan_text(q, t + 1)
            accepted = status in ("Accomplished", "Partially accomplished") and can
            rows.append(dict(
                qid=q, category=category(q), leaked=q in leaked, round_t=t,
                plan_len=n_steps(cur), stop_index=stop, status=status, can_answer_now=can,
                accepted=accepted, step1_agent=agent1(cur),
                rationale="",  # not logged for this run (see summary.md)
                next_plan_len=n_steps(nxt) if nxt is not None else "",
                next_plan_identical=(norm(nxt) == norm(cur)) if nxt is not None else "",
                next_plan_equals_prefix=(norm(nxt) == norm(trunc)) if nxt is not None else "",
            ))
        elif valid:
            raise RuntimeError(f"valid round without spiral file: Q{q} t{t}")
        t += 1

with open(os.path.join(OUT, "verdicts.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)

# ---- reconciliation ----
C = collections.Counter
na = [r for r in rows if r["status"] == "Not accomplished"]
acc = [r for r in rows if r["accepted"]]
pos_nocan = [r for r in rows if r["status"] != "Not accomplished" and not r["can_answer_now"]]
acc_q = {r["qid"] for r in acc}
lines = [
    f"verdicts: {len(rows)} (paper 286)",
    f"accepted: {len(acc)} (paper 69)",
    f"Not accomplished: {len(na)} (paper 197)",
    f"positive without can_answer_now: {len(pos_nocan)} (paper 20)",
    f"NA stopping at step 1: {sum(r['stop_index']==1 for r in na)} (paper 144)",
    f"queries with an accepted plan: {len(acc_q)} of {len(all_ids)} (paper 69 of 141)",
    f"accepted by round: {dict(sorted(C(r['round_t'] for r in acc).items()))} (paper 28/25/16)",
    f"status x can_answer_now: {dict(C((r['status'], r['can_answer_now']) for r in rows))}",
    f"rounds failing format validation (no verdict): {sum(1 for q in all_ids for t in range(3) if os.path.exists(f'{PLAN}/Q_{q}/Model_16_Q_{q}_valid_{t}.txt') and 'ok: False' in read(f'{PLAN}/Q_{q}/Model_16_Q_{q}_valid_{t}.txt'))}",
    f"sanity: Partially accomplished with stop_index != plan_len: {sum(1 for r in rows if r['status']=='Partially accomplished' and r['stop_index']!=r['plan_len'])}",
    f"sanity: stop_index > plan_len: {sum(1 for r in rows if r['stop_index']>r['plan_len'])}",
]
open(os.path.join(OUT, "reconciliation.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

# ---- Step-4 tables ----
md = []
def table(title, keyf, subset, cols=(1, 2, 3, 4)):
    md.append(f"\n**{title}**\n")
    md.append("| group | n NA | " + " | ".join(f"stop={c}" for c in cols) + " | share stop=1 |")
    md.append("|---|---|" + "---|" * len(cols) + "---|")
    g = collections.defaultdict(list)
    for r in subset: g[keyf(r)].append(r)
    for k in sorted(g, key=str):
        v = g[k]; c = C(r["stop_index"] for r in v)
        md.append(f"| {k} | {len(v)} | " + " | ".join(str(c.get(x, 0)) for x in cols) + f" | {c.get(1,0)/len(v):.2f} |")
    v = subset; c = C(r["stop_index"] for r in v)
    md.append(f"| all | {len(v)} | " + " | ".join(str(c.get(x, 0)) for x in cols) + f" | {c.get(1,0)/len(v):.2f} |")

table("Not accomplished: stop_index by plan length (plan_len)", lambda r: f"len={r['plan_len']}", na)
table("Not accomplished: stop_index by category", lambda r: r["category"], na)
table("Not accomplished: stop_index by step-1 agent", lambda r: r["step1_agent"], na)
table("Not accomplished: stop_index by round", lambda r: f"round {r['round_t']}", na)
table("Not accomplished: stop_index by leakage set", lambda r: "leaked" if r["leaked"] else "clean", na)

# all verdicts by status x stop_index
md.append("\n**All 286 verdicts: status x stop_index**\n")
md.append("| status | stop=1 | 2 | 3 | 4 | total |"); md.append("|---|---|---|---|---|---|")
for s in ("Accomplished", "Partially accomplished", "Not accomplished"):
    c = C(r["stop_index"] for r in rows if r["status"] == s)
    md.append(f"| {s} | " + " | ".join(str(c.get(x, 0)) for x in (1, 2, 3, 4)) + f" | {sum(c.values())} |")

# plan length of all evaluated plans
md.append("\n**Length of plans that received a verdict**\n")
c = C(r["plan_len"] for r in rows)
md.append("| plan_len | " + " | ".join(str(k) for k in sorted(c)) + " |")
md.append("|---|" + "---|" * len(c))
md.append("| n | " + " | ".join(str(c[k]) for k in sorted(c)) + " |")

# what happens after a step-1 rejection
s1 = [r for r in na if r["stop_index"] == 1]
byq = collections.defaultdict(dict)
for r in rows: byq[r["qid"]][r["round_t"]] = r
nxt_exists = [r for r in s1 if r["next_plan_len"] != ""]
md.append("\n**Round after a step-1 Not accomplished (n=%d)**\n" % len(s1))
md.append(f"- next-round plan logged: {len(nxt_exists)} of {len(s1)}")
md.append(f"- next plan identical to the rejected plan: {sum(r['next_plan_identical'] is True for r in nxt_exists)}")
md.append(f"- next plan equals the critic's 1-step prefix: {sum(r['next_plan_equals_prefix'] is True for r in nxt_exists)}")
cl = C(r["next_plan_len"] for r in nxt_exists)
md.append("- next plan length: " + ", ".join(f"{k} steps: {cl[k]}" for k in sorted(cl, key=lambda x: (x == '', x))))
cc = C((r["plan_len"], r["next_plan_len"]) for r in nxt_exists)
md.append("- (rejected len -> next len): " + ", ".join(f"{a}->{b}: {n}" for (a, b), n in sorted(cc.items())))
md.append(f"- shorter / same length / longer: {sum(r['next_plan_len']<r['plan_len'] for r in nxt_exists)} / "
          f"{sum(r['next_plan_len']==r['plan_len'] for r in nxt_exists)} / {sum(r['next_plan_len']>r['plan_len'] for r in nxt_exists)}")
# next verdict
nv = C()
for r in s1:
    v = byq[r["qid"]].get(r["round_t"] + 1)
    if v is None:
        nv["no verdict (last round, or next plan failed validation)" if r["round_t"] < 2 else "no verdict (round 2 was the last)"] += 1
    else:
        nv[("accepted" if v["accepted"] else v["status"]) + (f", stop={v['stop_index']}")] += 1
md.append("- verdict in the following round: " + "; ".join(f"{k}: {v}" for k, v in sorted(nv.items())))
ident_next = [r for r in s1 if r["next_plan_identical"] is True and byq[r["qid"]].get(r["round_t"] + 1)]
md.append(f"- identical plan returned AND then accepted (Figure-4 pattern): "
          f"{sum(byq[r['qid']][r['round_t']+1]['accepted'] for r in ident_next)} of {len(ident_next)} identical-with-verdict")
s1q = sorted({r["qid"] for r in s1})
md.append(f"- queries with >=1 step-1 rejection: {len(s1q)}; of these finally accepted: {sum(q in acc_q for q in s1q)}; fallback: {sum(q not in acc_q for q in s1q)}")
# final plan length of accepted vs fallback
def final_len(q):
    s = read(f"{PLAN}/Model_16_Q_{q}_plan.txt"); return n_steps(s.split("Plan:\n", 1)[-1])
fl = {q: final_len(q) for q in all_ids}
md.append(f"- mean final plan length: queries with a step-1 rejection {sum(fl[q] for q in s1q)/len(s1q):.2f}; "
          f"queries without {sum(fl[q] for q in all_ids if q not in s1q)/max(1,len([q for q in all_ids if q not in s1q])):.2f}")
first_s1 = [r for r in s1 if r["round_t"] == 0]
md.append(f"- round-0 verdicts that are step-1 NA: {len(first_s1)} of {sum(1 for r in rows if r['round_t']==0)} round-0 verdicts")

open(os.path.join(OUT, "tables.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))

# ---- critic consistency on identical re-submitted plans (any status) ----
pairs = []
for r in rows:
    v = byq[r["qid"]].get(r["round_t"] + 1)
    if v is not None and r["next_plan_identical"] is True and not r["accepted"]:
        pairs.append((r, v))
md2 = ["\n**Identical plan re-evaluated in the next round (critic repeatability)**\n",
       f"- pairs: {len(pairs)}",
       f"- same status and same stop_index: {sum(a['status']==b['status'] and a['stop_index']==b['stop_index'] for a,b in pairs)}",
       "- transitions: " + "; ".join(f"{k}: {n}" for k, n in sorted(C(
           (a["status"] + "@" + str(a["stop_index"]),
            ("accepted" if b["accepted"] else b["status"]) + "@" + str(b["stop_index"])) for a, b in pairs).items(),
           key=lambda x: -x[1]))]
s1p = [(a, b) for a, b in pairs if a["status"] == "Not accomplished" and a["stop_index"] == 1]
md2.append(f"- of these, step-1 NA re-evaluated: {len(s1p)}; again step-1 NA: {sum(b['status']=='Not accomplished' and b['stop_index']==1 for a,b in s1p)}; accepted: {sum(b['accepted'] for a,b in s1p)}")
open(os.path.join(OUT, "tables.md"), "a").write("\n".join(md2) + "\n")
print("\n".join(md2))
