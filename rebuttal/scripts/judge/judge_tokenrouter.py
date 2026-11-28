"""Re-score end-to-end correctness with a judge from a different model family (PP1B W1).

Rebuilds the judging protocol of Appendix C of the paper:
  item = query + benchmark reference ("characteristic form") + outputs of every executed step
  label = correct (1) / partial (0.5) / incorrect (0)
Differences from the paper's protocol (report these):
  * judge model: a TokenRouter model (default: free DeepSeek), not two Claude sessions
  * one API call per item, not one session per batch file of ~70 items
  * the rubric text is rebuilt from Appendix C; the original rubric file is in the supplement, not here
  * --truncate 0 (default) keeps the full step outputs; --truncate 1500 reproduces the paper's cap

Items are blinded: the prompt never names the system, and items are shuffled with a fixed seed.
Results are cached in a JSONL file, so an interrupted run resumes where it stopped.
The API key is read from .env.local and never printed.
"""

import argparse
import glob
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
TRAJ_DIR = f"{REPO}/benchmark/cods_track1/track1_result/trajectory"
SCENARIOS = f"{REPO}/scenarios/all_utterance.jsonl"
ENV_FILE = f"{REPO}/benchmark/cods_track1/.env.local"
API_URL = "https://api.tokenrouter.com/v1/chat/completions"

SYSTEMS = {
    "BASE": "[BASE]Model_16",
    "SPIN-a": "[SPIN]Model_16",
    "SPIN-Sim": "[SPIN_wo_sim]Model_16",
    "SPIN-Critic": "[SPIN_wo_cri]Model_16",
    "SPIN-b": "[SPIRAL]Model_16",
}

RUBRIC = """You are grading whether an industrial AI agent answered a user's query correctly.

You receive:
- the user's query,
- the benchmark reference ("characteristic form"), which describes what a correct response must contain,
- the outputs of every step the agent executed, in order.

Assign exactly one label:
- correct: the outputs deliver what the reference requires. A pointer to a file counts when the reference allows a file reference.
- partial: an important element required by the reference is missing or partly wrong.
- incorrect: the outputs are wrong or missing, report a failure without giving the result, or contradict the reference.

Rules:
- Judge only whether the query is answered as the reference requires. Do not penalize extra, unrequested actions.
- Do not reward length or verbosity.
- You cannot open files. Judge from the text you are given.

Respond with ONLY one JSON object and nothing else:
{"label": "correct" | "partial" | "incorrect", "reason": "<one short sentence>"}"""

LABEL_SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}

# AssetOpsBench's public judge: ReActXen evaluation_agent prompt, used verbatim.
# Path to a clone of the public ReActXen repository (git clone https://github.com/IBM/ReActXen).
EVAL_PROMPT_FILE = os.path.join(os.environ.get("REACTXEN_ROOT", "ReActXen"),
                                "src/reactxen/agents/evaluation_agent/result_evaluation_prompt.py")
EVAL_KEYS = ["task_completion", "data_retrieval_accuracy", "generalized_result_verification",
             "agent_sequence_correct", "clarity_and_justification", "hallucinations"]


def load_eval_template():
    ns = {}
    exec(open(EVAL_PROMPT_FILE, encoding="utf-8").read(), ns)
    return ns["system_prompt_template"]


def read_key():
    if os.environ.get("TOKENROUTER_API_KEY"):
        return os.environ["TOKENROUTER_API_KEY"]
    with open(ENV_FILE, encoding="utf-8") as f:
        for line in f:
            if line.startswith("TOKENROUTER_API_KEY="):
                return line.split("=", 1)[1].strip()
    sys.exit("TOKENROUTER_API_KEY not found in .env.local")


def load_scenarios():
    out = {}
    with open(SCENARIOS, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                out[int(d["id"])] = d
    return out


def step_output(step):
    r = step.get("response")
    if r is None or str(r).strip() == "":
        r = (step.get("logs") or {}).get("final_answer", "")
    return str(r)


def capped_items(results_root, systems):
    """(system, qid) pairs that hit the per-scenario token cap; they count as incorrect unjudged."""
    out = set()
    for name in systems:
        ev = os.path.join(results_root, "llm_calls", f"{name}.jsonl.events")
        if os.path.exists(ev):
            for line in open(ev):
                e = json.loads(line)
                if e.get("event") == "scenario_cap":
                    out.add((name, int(e["qid"])))
    return out


def build_items(systems, truncate, results_root=None, skip=()):
    """Paper runs by default; with results_root, the rebuttal runs ([<tag>]Model_16 folders)."""
    scen = load_scenarios()
    items = []
    for name in systems:
        if results_root:
            d = os.path.join(results_root, "trajectory", f"[{name}]Model_16")
        else:
            d = os.path.join(TRAJ_DIR, SYSTEMS[name])
        for path in glob.glob(glob.escape(d) + "/Q_*_trajectory.json"):
            qid = int(re.search(r"Q_(\d+)_trajectory", path).group(1))
            if qid not in scen or (name, qid) in skip:
                continue
            traj = json.load(open(path, encoding="utf-8")).get("trajectory", []) or []
            outs, think = [], []
            for i, s in enumerate(traj, 1):
                o = step_output(s)
                if truncate and len(o) > truncate:
                    o = o[:truncate]
                outs.append(f"[Step {i}] {o}")
                think.append({"step": i, "task_description": s.get("task_description", ""),
                              "agent_name": s.get("agent_name", ""), "response": o})
            items.append({"system": name, "qid": qid, "query": scen[qid]["text"],
                          "reference": scen[qid].get("characteristic_form", ""),
                          "outputs": "\n\n".join(outs) if outs else "(no step was executed)",
                          # evaluation_agent inputs (as in src/evaluation/analyze.py: the trajectory
                          # as JSON for agent_think, the final answer for agent_response)
                          "think": json.dumps(think, ensure_ascii=False),
                          "final": outs[-1].split("] ", 1)[1] if outs else ""})
    return items


def make_prompt(it):
    return (f"{RUBRIC}\n\n=== Query ===\n{it['query']}\n\n=== Reference ===\n{it['reference']}\n\n"
            f"=== Step outputs ===\n{it['outputs']}\n")


def call(key, model, prompt, max_tokens, max_wait=3600, reasoning_effort=None):
    """Retry rate limits and server errors patiently (up to max_wait seconds per item)."""
    payload = {"model": model, "temperature": 0, "max_tokens": max_tokens,
               "messages": [{"role": "user", "content": prompt}]}
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    body = json.dumps(payload).encode()
    waited, a, last = 0, 0, None
    while True:
        req = urllib.request.Request(API_URL, data=body, method="POST", headers={
            "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}"
            if e.code not in (408, 409, 425, 429, 500, 502, 503, 504):
                return {"error": last}
        except Exception as e:  # network errors
            last = repr(e)
        delay = min(120, 5 * 2 ** min(a, 5))
        if waited + delay > max_wait:
            return {"error": f"gave up after {waited}s: {last}"}
        time.sleep(delay); waited += delay; a += 1


def parse_label(text):
    if not text:
        return None, ""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            d = json.loads(m.group(0))
            lab = str(d.get("label", "")).strip().lower()
            if lab in LABEL_SCORE:
                return lab, str(d.get("reason", ""))
        except json.JSONDecodeError:
            pass
    m = re.search(r'"label"\s*:\s*"(correct|partial|incorrect)"', text, re.I)
    return (m.group(1).lower(), "") if m else (None, "")


def parse_eval(text):
    """Parse the evaluation_agent JSON (six booleans). Returns dict or None."""
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        d = {}
        for k in EVAL_KEYS:
            mm = re.search(rf'"{k}"\s*:\s*(true|false)', m.group(0), re.I)
            if mm:
                d[k] = mm.group(1).lower() == "true"
    if not all(isinstance(d.get(k), bool) for k in EVAL_KEYS):
        return None
    return {k: d[k] for k in EVAL_KEYS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default="BASE,SPIN-a")
    ap.add_argument("--model", default="deepseek/deepseek-v4.1-flash-1017-free")
    ap.add_argument("--truncate", type=int, default=0, help="0 = no truncation; 1500 = paper's cap")
    ap.add_argument("--limit", type=int, default=0, help="judge only the first N shuffled items")
    ap.add_argument("--max-tokens", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--out", required=True)
    ap.add_argument("--judge", choices=["appc", "evalagent"], default="appc",
                    help="appc = rubric rebuilt from Appendix C; evalagent = ReActXen evaluation_agent prompt")
    ap.add_argument("--results-root", default=None,
                    help="judge the rebuttal runs under this folder ([<tag>]Model_16); capped scenarios are skipped")
    ap.add_argument("--reasoning-effort", default=None, help="e.g. low (gpt-5 family)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--stop-file", default=os.path.join(REPO, "rebuttal/results/runs/STOP_BUDGET"))
    a = ap.parse_args()

    key = read_key()
    eval_tpl = load_eval_template() if a.judge == "evalagent" else None
    systems = a.systems.split(",")
    skip = capped_items(a.results_root, systems) if a.results_root else set()
    items = build_items(systems, a.truncate, a.results_root, skip)
    random.Random(a.seed).shuffle(items)
    for i, it in enumerate(items):
        it["item_id"] = f"it{i:04d}"
    if a.limit:
        items = items[:a.limit]

    done = set()
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                if d.get("label") or d.get("eval"):
                    done.add((d["system"], d["qid"]))
    todo = [it for it in items if (it["system"], it["qid"]) not in done]
    print(f"{len(items)} items, {len(done)} already labeled, {len(todo)} to do, skipped capped {len(skip)}, "
          f"model={a.model}, truncate={a.truncate}", flush=True)

    import threading
    from concurrent.futures import ThreadPoolExecutor
    lock = threading.Lock()

    def judge_one(it):
        if a.stop_file and os.path.exists(a.stop_file):
            return None
        t0 = time.time()
        if a.judge == "evalagent":
            prompt = eval_tpl.format(question=it["query"], agent_think=it["think"],
                                     agent_response=it["final"], characteristic_answer=it["reference"])
        else:
            prompt = make_prompt(it)
        resp = call(key, a.model, prompt, a.max_tokens, reasoning_effort=a.reasoning_effort)
        text, usage, err = "", {}, resp.get("error")
        if not err:
            text = resp["choices"][0]["message"].get("content") or ""
            usage = resp.get("usage", {})
        if a.judge == "evalagent":
            ev, label, reason = parse_eval(text), None, ""
        else:
            ev = None
            label, reason = parse_label(text)
        rec = {"item_id": it["item_id"], "system": it["system"], "qid": it["qid"], "judge": a.judge,
               "eval": ev, "label": label, "score": LABEL_SCORE.get(label), "reason": reason,
               "raw": text[:2000], "error": err, "model": a.model, "truncate": a.truncate,
               "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
               "seconds": round(time.time() - t0, 1)}
        with lock:
            with open(a.out, "a", encoding="utf-8") as fo:
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"{it['item_id']} {it['system']} Q{it['qid']} label={label} err={bool(err)} {rec['seconds']}s", flush=True)
        return rec

    with ThreadPoolExecutor(max(1, a.workers)) as ex:
        list(ex.map(judge_one, todo))


if __name__ == "__main__":
    main()
