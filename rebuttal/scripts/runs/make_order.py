"""Shared scenario order for the rebuttal runs: categories interleaved, random within category.

All six runs use the same order, so the set of scenarios finished in every run grows evenly
and a run stopped early still covers every category. Seed fixed for reproducibility.
Prints, for one run tag, the scenarios that run has not finished yet, in that order.
Usage: python3 make_order.py TAG
"""
import json
import os
import random
import sys

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
SCEN = os.path.join(REPO, "scenarios/all_utterance.jsonl")
RES = os.path.join(REPO, "rebuttal/results/runs")
SEED = 20261126

by_type = {}
for line in open(SCEN, encoding="utf-8"):
    if line.strip():
        d = json.loads(line)
        by_type.setdefault(d.get("type", "?"), []).append(int(d["id"]))
rng = random.Random(SEED)
queues = []
for t in sorted(by_type):
    ids = sorted(by_type[t])
    rng.shuffle(ids)
    queues.append(ids)
order = []
while any(queues):
    for q in queues:
        if q:
            order.append(q.pop(0))

tag = sys.argv[1]
exp_dir = os.path.join(RES, "exp", f"[{tag}]Model_16")
done = set()
if os.path.isdir(exp_dir):
    for f in os.listdir(exp_dir):
        try:
            done.add(int(f.split("_Q_")[1].split("_")[0]))
        except Exception:
            pass
print(",".join(str(q) for q in order if q not in done))
