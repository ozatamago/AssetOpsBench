#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def normalize_text(x: Any) -> str:
    if x is None:
        return ""
    return str(x).strip()


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def dump_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def extract_qid_from_plan_filename(path: Path) -> Optional[str]:
    # e.g. Model_16_Q_1_plan.txt
    m = re.search(r"_Q_(\d+)_plan\.txt$", path.name)
    if m:
        return str(int(m.group(1)))

    # fallback
    m = re.search(r"Q[_-]?(\d+)", path.name, flags=re.IGNORECASE)
    if m:
        return str(int(m.group(1)))
    return None


def extract_json_block_after_marker(text: str, marker: str) -> Dict[str, Any]:
    idx = text.find(marker)
    if idx < 0:
        raise ValueError(f"Marker not found: {marker}")

    tail = text[idx + len(marker):].lstrip()

    brace_start = tail.find("{")
    if brace_start < 0:
        raise ValueError("No JSON object found after marker.")

    s = tail[brace_start:]

    depth = 0
    in_string = False
    escape = False
    end_idx = None

    for i, ch in enumerate(s):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end_idx = i + 1
                break

    if end_idx is None:
        raise ValueError("Could not find end of JSON object.")

    json_text = s[:end_idx]
    return json.loads(json_text)


# -----------------------------------------------------------------------------
# Plan parsing
# -----------------------------------------------------------------------------

def parse_plan_txt(path: Path) -> List[Dict[str, Any]]:
    text = read_text(path)
    qid = extract_qid_from_plan_filename(path)
    if qid is None:
        raise ValueError(f"Could not extract qid from filename: {path}")

    plan_obj = extract_json_block_after_marker(text, "Conditional Plan JSON:")
    nodes = plan_obj.get("nodes", [])
    if not isinstance(nodes, list):
        raise ValueError(f"'nodes' is not a list in {path}")

    out: List[Dict[str, Any]] = []
    for node in nodes:
        if not isinstance(node, dict):
            continue

        node_id = normalize_text(node.get("id"))
        if not node_id:
            continue

        out.append(
            {
                "qid": qid,
                "node_id": node_id,
                "task": normalize_text(node.get("task")),
                "agent": normalize_text(node.get("agent")),
                "deps": node.get("deps", []),
                "node_contract": normalize_text(node.get("node_contract")),
                "planner_verify": bool(node.get("verification", False)),
                "plan_path": str(path),
            }
        )
    return out


def load_plans_from_dir(plan_dir: Path) -> List[Dict[str, Any]]:
    if not plan_dir.exists():
        raise FileNotFoundError(f"plan dir not found: {plan_dir}")
    if not plan_dir.is_dir():
        raise NotADirectoryError(f"plan dir is not a directory: {plan_dir}")

    rows: List[Dict[str, Any]] = []
    for path in sorted(plan_dir.glob("*.txt")):
        try:
            rows.extend(parse_plan_txt(path))
        except Exception as e:
            print(f"[warning] failed to parse {path}: {e}")
    return rows


# -----------------------------------------------------------------------------
# Gold loading
# -----------------------------------------------------------------------------

def extract_qid_from_gold_row(row: Dict[str, Any]) -> Optional[str]:
    for key in ("qid", "QID", "question_id"):
        value = row.get(key)
        if value is not None:
            m = re.search(r"(\d+)", str(value))
            if m:
                return str(int(m.group(1)))
    return None


def extract_node_id_from_gold_row(row: Dict[str, Any]) -> Optional[str]:
    for key in ("node_id", "id"):
        value = row.get(key)
        if value is not None:
            s = normalize_text(value)
            if s:
                return s
    return None


def load_gold_rows(gold_json_path: Path, gold_field: str) -> Dict[Tuple[str, str], Dict[str, Any]]:
    obj = read_json(gold_json_path)
    if not isinstance(obj, list):
        raise ValueError("gold JSON must be a list of row dicts.")

    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for row in obj:
        if not isinstance(row, dict):
            continue

        qid = extract_qid_from_gold_row(row)
        node_id = extract_node_id_from_gold_row(row)
        if qid is None or node_id is None:
            continue

        gold_value = row.get(gold_field)
        if gold_value is None:
            continue

        out[(qid, node_id)] = {
            "qid": qid,
            "node_id": node_id,
            "gold_verify": bool(gold_value),
            "source_row": row,
        }

    return out


# -----------------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------------

def compute_binary_metrics(joined_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    tp = fp = fn = tn = 0
    evaluated = 0

    for row in joined_rows:
        pred = row.get("planner_verify")
        gold = row.get("gold_verify")
        if pred is None or gold is None:
            continue

        pred_b = bool(pred)
        gold_b = bool(gold)
        evaluated += 1

        if pred_b and gold_b:
            tp += 1
        elif pred_b and not gold_b:
            fp += 1
        elif (not pred_b) and gold_b:
            fn += 1
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    accuracy = (tp + tn) / evaluated if evaluated else 0.0

    return {
        "num_evaluated_nodes": evaluated,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }


def join_plan_and_gold(
    plan_rows: List[Dict[str, Any]],
    gold_rows: Dict[Tuple[str, str], Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    joined: List[Dict[str, Any]] = []
    unmatched_plan_rows: List[Dict[str, Any]] = []

    for row in plan_rows:
        key = (row["qid"], row["node_id"])
        gold = gold_rows.get(key)
        if gold is None:
            unmatched_plan_rows.append(row)
            continue

        joined.append(
            {
                **row,
                "gold_verify": gold["gold_verify"],
            }
        )

    return joined, unmatched_plan_rows


def collect_mismatches(joined_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    mismatches = []
    for row in joined_rows:
        pred = bool(row["planner_verify"])
        gold = bool(row["gold_verify"])
        if pred != gold:
            mismatches.append(
                {
                    "qid": row["qid"],
                    "node_id": row["node_id"],
                    "task": row["task"],
                    "agent": row["agent"],
                    "node_contract": row["node_contract"],
                    "planner_verify": pred,
                    "gold_verify": gold,
                    "plan_path": row["plan_path"],
                }
            )
    return mismatches


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate planner verification assignment against gold verify labels "
            "using qid + node_id matching."
        )
    )
    parser.add_argument(
        "--plan-dir",
        required=True,
        help="Directory containing planner plan txt files such as Model_16_Q_1_plan.txt",
    )
    parser.add_argument(
        "--gold-json",
        required=True,
        help=(
            "Path to a JSON list containing node-level gold rows, e.g. "
            "oracle_rows_with_threshold.json or rows_with_joined_frequency_model.json"
        ),
    )
    parser.add_argument(
        "--gold-field",
        default="gold_verify",
        help="Field in --gold-json to use as the gold verification label.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to save joined rows, mismatches, and summary.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    plan_dir = Path(args.plan_dir)
    gold_json_path = Path(args.gold_json)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plan_rows = load_plans_from_dir(plan_dir)
    gold_rows = load_gold_rows(gold_json_path, gold_field=args.gold_field)

    joined_rows, unmatched_plan_rows = join_plan_and_gold(plan_rows, gold_rows)
    mismatches = collect_mismatches(joined_rows)
    metrics = compute_binary_metrics(joined_rows)

    summary = {
        "status": "ok",
        "plan_dir": str(plan_dir),
        "gold_json": str(gold_json_path),
        "gold_field": args.gold_field,
        "num_plan_nodes": len(plan_rows),
        "num_gold_rows": len(gold_rows),
        "num_joined_nodes": len(joined_rows),
        "num_unmatched_plan_nodes": len(unmatched_plan_rows),
        "match_coverage_over_plan_nodes": len(joined_rows) / len(plan_rows) if plan_rows else 0.0,
        "metrics": metrics,
    }

    dump_json(plan_rows, output_dir / "planner_verification_rows.json")
    dump_json(joined_rows, output_dir / "planner_verification_joined_rows.json")
    dump_json(unmatched_plan_rows, output_dir / "planner_verification_unmatched_plan_rows.json")
    dump_json(mismatches, output_dir / "planner_verification_mismatches.json")
    dump_json(summary, output_dir / "planner_verification_metrics_summary.json")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()