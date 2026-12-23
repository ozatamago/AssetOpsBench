#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional


STATUS_MAP = {
    "accomplished": "A",
    "partially accomplished": "P",
    "not accomplished": "N",
    "error": "E",
    "exception": "E",
}

RECOVERY_NODE_RE = re.compile(r"^R_(S\d+)$")

SELECTED_TRANSITIONS = [
    "P->A",
    "N->A",
    "E->A",
    "E->P",
    "E->N",
    "N->P",
    "P->N",
    "A->P",
    "A->N",
    "A->E",
    "P->E",
    "N->E",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze status transitions from source nodes S_i to their "
            "corresponding recovery nodes R_Si, and save summary tables "
            "and a transition bar chart."
        )
    )

    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--trajectory_path",
        type=str,
        default="",
        help="Path to one trajectory JSON file.",
    )
    target.add_argument(
        "--trajectory_dir",
        type=str,
        default="",
        help="Path to a directory containing Q_*_trajectory.json files.",
    )

    parser.add_argument(
        "--output_path",
        type=str,
        default="",
        help=(
            "Optional path to save the main result JSON. "
            "If omitted, print to stdout only."
        ),
    )
    parser.add_argument(
        "--plot-title",
        type=str,
        default="Recovery transition counts",
        help="Title for the transition bar chart.",
    )
    return parser.parse_args()


def normalize_status(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    return STATUS_MAP.get(str(raw).strip().lower())


def extract_status_from_reviews(reviews: Any) -> Optional[str]:
    if not isinstance(reviews, list):
        return None

    for item in reviews:
        if not isinstance(item, str):
            continue
        m = re.search(r"Task Status:\s*(.+)", item)
        if m:
            return normalize_status(m.group(1))
    return None


def extract_status(node: Dict[str, Any]) -> Optional[str]:
    """
    Expected schema:
    - response = [<free text>, {"status": "...", ...}]
    Fallbacks:
    - response may be a dict with "status"
    - reviews may contain 'Task Status: ...'
    """
    response = node.get("response")

    if isinstance(response, list):
        for item in response:
            if isinstance(item, dict) and "status" in item:
                status = normalize_status(item.get("status"))
                if status is not None:
                    return status

    if isinstance(response, dict) and "status" in response:
        status = normalize_status(response.get("status"))
        if status is not None:
            return status

    status = extract_status_from_reviews(node.get("reviews"))
    if status is not None:
        return status

    return None


def extract_qid(path: Path) -> Optional[int]:
    m = re.search(r"Q_(\d+)_trajectory\.json$", path.name)
    if m:
        return int(m.group(1))
    return None


def transition_key(src: Optional[str], dst: Optional[str]) -> str:
    s = src if src is not None else "UNK"
    d = dst if dst is not None else "UNK"
    return f"{s}->{d}"


def analyze_one_trajectory(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    traj = data.get("trajectory", [])
    if not isinstance(traj, list):
        raise ValueError(f"'trajectory' is not a list: {path}")

    node_status: Dict[str, Optional[str]] = {}
    for node in traj:
        if not isinstance(node, dict):
            continue
        node_id = node.get("node_id")
        if not isinstance(node_id, str):
            continue
        node_status[node_id] = extract_status(node)

    pairs: List[Dict[str, Any]] = []
    transition_counts: Counter[str] = Counter()

    for node_id, recovery_status in node_status.items():
        m = RECOVERY_NODE_RE.match(node_id)
        if not m:
            continue

        source_id = m.group(1)
        source_status = node_status.get(source_id)
        tkey = transition_key(source_status, recovery_status)
        transition_counts[tkey] += 1

        pairs.append(
            {
                "source_node_id": source_id,
                "recovery_node_id": node_id,
                "source_status": source_status,
                "recovery_status": recovery_status,
                "transition": tkey,
            }
        )

    summary = {
        "trajectory_path": str(path),
        "qid": extract_qid(path),
        "num_recovery_pairs": len(pairs),
        "transition_counts": dict(transition_counts),

        "num_source_PNE": sum(
            1 for p in pairs if p["source_status"] in {"P", "N", "E"}
        ),
        "num_improved_PNE_to_A": sum(
            1 for p in pairs
            if p["source_status"] in {"P", "N", "E"} and p["recovery_status"] == "A"
        ),

        "num_A_to_P": transition_counts["A->P"],
        "num_A_to_N": transition_counts["A->N"],
        "num_A_to_E": transition_counts["A->E"],
        "num_A_to_PNE": (
            transition_counts["A->P"]
            + transition_counts["A->N"]
            + transition_counts["A->E"]
        ),
        "num_P_to_N": transition_counts["P->N"],
        "num_P_to_E": transition_counts["P->E"],
        "num_N_to_E": transition_counts["N->E"],
        "num_P_or_N_to_E": transition_counts["P->E"] + transition_counts["N->E"],

        "pairs": pairs,
    }
    return summary


def aggregate_file_results(file_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    total_transition_counts: Counter[str] = Counter()

    for fr in file_results:
        total_transition_counts.update(fr.get("transition_counts", {}))

    total_source_pne = sum(fr["num_source_PNE"] for fr in file_results)
    total_improved_pne_to_a = sum(fr["num_improved_PNE_to_A"] for fr in file_results)

    selected_transition_counts = {
        key: int(total_transition_counts.get(key, 0))
        for key in SELECTED_TRANSITIONS
    }

    total = {
        "num_files": len(file_results),
        "total_recovery_pairs": sum(fr["num_recovery_pairs"] for fr in file_results),
        "total_source_PNE": total_source_pne,
        "total_improved_PNE_to_A": total_improved_pne_to_a,
        "improvement_rate_PNE_to_A": (
            total_improved_pne_to_a / total_source_pne if total_source_pne else 0.0
        ),

        "total_A_to_P": sum(fr["num_A_to_P"] for fr in file_results),
        "total_A_to_N": sum(fr["num_A_to_N"] for fr in file_results),
        "total_A_to_E": sum(fr["num_A_to_E"] for fr in file_results),
        "total_A_to_PNE": sum(fr["num_A_to_PNE"] for fr in file_results),

        "total_E_to_P": sum(fr["transition_counts"].get("E->P", 0) for fr in file_results),
        "total_E_to_N": sum(fr["transition_counts"].get("E->N", 0) for fr in file_results),
        "total_N_to_P": sum(fr["transition_counts"].get("N->P", 0) for fr in file_results),

        "total_P_to_N": sum(fr["num_P_to_N"] for fr in file_results),
        "total_P_to_E": sum(fr["num_P_to_E"] for fr in file_results),
        "total_N_to_E": sum(fr["num_N_to_E"] for fr in file_results),
        "total_P_or_N_to_E": sum(fr["num_P_or_N_to_E"] for fr in file_results),

        "transition_counts": dict(total_transition_counts),
        "selected_transition_counts": selected_transition_counts,
        "files": file_results,
    }

    return total


def build_summary_table_rows(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [
        {
            "metric": "total_recovery_pairs",
            "value": result["total_recovery_pairs"],
        },
        {
            "metric": "total_source_PNE",
            "value": result["total_source_PNE"],
        },
        {
            "metric": "total_improved_PNE_to_A",
            "value": result["total_improved_PNE_to_A"],
        },
        {
            "metric": "improvement_rate_PNE_to_A",
            "value": result["improvement_rate_PNE_to_A"],
        },
                {
            "metric": "total_E_to_P",
            "value": result["total_E_to_P"],
        },
        {
            "metric": "total_E_to_N",
            "value": result["total_E_to_N"],
        },
        {
            "metric": "total_N_to_P",
            "value": result["total_N_to_P"],
        },
        {
            "metric": "total_A_to_PNE",
            "value": result["total_A_to_PNE"],
        },
        {
            "metric": "total_P_or_N_to_E",
            "value": result["total_P_or_N_to_E"],
        },
        {
            "metric": "total_A_to_P",
            "value": result["total_A_to_P"],
        },
        {
            "metric": "total_A_to_N",
            "value": result["total_A_to_N"],
        },
        {
            "metric": "total_A_to_E",
            "value": result["total_A_to_E"],
        },
        {
            "metric": "total_P_to_N",
            "value": result["total_P_to_N"],
        },
        {
            "metric": "total_P_to_E",
            "value": result["total_P_to_E"],
        },
        {
            "metric": "total_N_to_E",
            "value": result["total_N_to_E"],
        },
    ]


def save_summary_csv(rows: List[Dict[str, Any]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "value"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot_selected_transitions(
    result: Dict[str, Any],
    out_png: Path,
    out_pdf: Path,
    title: str,
) -> None:
    import matplotlib.pyplot as plt

    counts = result["selected_transition_counts"]
    labels = SELECTED_TRANSITIONS
    values = [counts.get(k, 0) for k in labels]

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    bars = ax.bar(labels, values)

    ax.set_title(title)
    ax.set_xlabel("Transition")
    ax.set_ylabel("Count")
    ax.set_xticklabels(labels, rotation=30, ha="right")

    ymax = max(values) if values else 0
    ax.set_ylim(0, max(1, ymax * 1.15))

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            str(value),
            ha="center",
            va="bottom",
        )

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_pdf)
    plt.close(fig)


def print_human_summary(result: Dict[str, Any]) -> None:
    print("=" * 80)
    print("Recovery summary")
    print("-" * 80)
    print(f"num_files: {result['num_files']}")
    print(f"total_recovery_pairs: {result['total_recovery_pairs']}")
    print(f"total_source_PNE: {result['total_source_PNE']}")
    print(f"total_improved_PNE_to_A: {result['total_improved_PNE_to_A']}")
    print(f"improvement_rate_PNE_to_A: {result['improvement_rate_PNE_to_A']:.4f}")
    print(f"total_E_to_P: {result['total_E_to_P']}")
    print(f"total_E_to_N: {result['total_E_to_N']}")
    print(f"total_N_to_P: {result['total_N_to_P']}")
    print(f"total_A_to_PNE: {result['total_A_to_PNE']}")
    print(f"total_P_or_N_to_E: {result['total_P_or_N_to_E']}")
    print("selected_transition_counts:")
    for key in SELECTED_TRANSITIONS:
        print(f"  {key}: {result['selected_transition_counts'].get(key, 0)}")


def main() -> None:
    args = parse_args()

    if args.trajectory_path:
        paths = [Path(args.trajectory_path)]
    else:
        root = Path(args.trajectory_dir)
        paths = sorted(
            root.glob("Q_*_trajectory.json"),
            key=lambda p: (extract_qid(p) is None, extract_qid(p), p.name),
        )

    file_results = [analyze_one_trajectory(p) for p in paths]
    result = aggregate_file_results(file_results)

    text = json.dumps(result, indent=2, ensure_ascii=False)

    if args.output_path:
        out_path = Path(args.output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")

        stem = out_path.with_suffix("")
        summary_rows = build_summary_table_rows(result)

        summary_json_path = stem.parent / f"{stem.name}_summary_table.json"
        summary_csv_path = stem.parent / f"{stem.name}_summary_table.csv"
        transition_json_path = stem.parent / f"{stem.name}_selected_transitions.json"
        transition_png_path = stem.parent / f"{stem.name}_transition_bar.png"
        transition_pdf_path = stem.parent / f"{stem.name}_transition_bar.pdf"

        summary_json_path.write_text(
            json.dumps(summary_rows, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        save_summary_csv(summary_rows, summary_csv_path)

        transition_json_path.write_text(
            json.dumps(
                {
                    "selected_transition_counts": result["selected_transition_counts"],
                    "improvement_rate_PNE_to_A": result["improvement_rate_PNE_to_A"],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        plot_selected_transitions(
            result=result,
            out_png=transition_png_path,
            out_pdf=transition_pdf_path,
            title=args.plot_title,
        )

    print_human_summary(result)

    if not args.output_path:
        print(text)


if __name__ == "__main__":
    main()