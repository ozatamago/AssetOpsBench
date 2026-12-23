#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read per-stage FMA cache JSON files and plot a stacked bar chart "
            "of exact flag-id decomposition by stage."
        )
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        required=True,
        help="Path to the FMA cache directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory to save summary files and figures.",
    )
    parser.add_argument(
        "--label",
        type=str,
        default="oracle_verify_recovery",
        help="Label to use in output metadata and figure title.",
    )
    parser.add_argument(
        "--stages",
        type=str,
        default="4,5,6,7",
        help="Comma-separated stage numbers to include, e.g. 4,5,6,7",
    )
    parser.add_argument(
        "--plot-mode",
        choices=["count", "rate"],
        default="count",
        help="Plot raw counts or per-stage normalized proportions.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively search for JSON files.",
    )
    parser.add_argument(
        "--pretty-json",
        action="store_true",
        help="Print final summary JSON.",
    )
    parser.add_argument(
        "--plot-title",
        type=str,
        default="Post-verification bottleneck decomposition by stage",
        help="Figure title.",
    )
    return parser.parse_args()


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def parse_stage_set(stages_text: str) -> List[str]:
    out: List[str] = []
    for x in stages_text.split(","):
        x = x.strip()
        if x:
            out.append(x)
    return out


def extract_stage_number(data: Dict[str, Any], path: Path) -> Optional[str]:
    stage_name = data.get("stage_name")
    if isinstance(stage_name, str):
        m = re.search(r"stage(\d+)", stage_name, flags=re.IGNORECASE)
        if m:
            return m.group(1)

    m = re.search(r"stage(\d+)", path.name, flags=re.IGNORECASE)
    if m:
        return m.group(1)

    return None


def extract_qid(data: Dict[str, Any], path: Path) -> Optional[str]:
    value = data.get("qid")
    if isinstance(value, (int, str)):
        m = re.search(r"(\d+)", str(value))
        if m:
            return str(int(m.group(1)))

    m = re.search(r"Q[_-]?(\d+)", path.name, flags=re.IGNORECASE)
    if m:
        return str(int(m.group(1)))

    return None


def normalize_flag_record(raw_flag: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(raw_flag, dict):
        return None
    flag_name = raw_flag.get("flag")
    if not isinstance(flag_name, str) or not flag_name.strip():
        return None
    return {
        "flag": flag_name.strip(),
        "reason": raw_flag.get("reason"),
        "evidence_refs": raw_flag.get("evidence_refs"),
    }


def extract_stage_flags(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    result = data.get("result")
    if isinstance(result, dict) and isinstance(result.get("flags"), list):
        out = []
        for raw in result["flags"]:
            item = normalize_flag_record(raw)
            if item is not None:
                out.append(item)
        return out

    if isinstance(data.get("flags"), list):
        out = []
        for raw in data["flags"]:
            item = normalize_flag_record(raw)
            if item is not None:
                out.append(item)
        return out

    return []


def sort_flag_key(flag_name: str) -> Tuple[int, ...]:
    nums = re.findall(r"\d+", flag_name)
    if nums:
        return tuple(int(x) for x in nums)
    return (10**9,)


def scan_cache_dir(cache_dir: Path, recursive: bool) -> List[Path]:
    if not cache_dir.exists():
        raise FileNotFoundError(f"Directory does not exist: {cache_dir}")
    if not cache_dir.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {cache_dir}")

    pattern = "**/*.json" if recursive else "*.json"
    return sorted(cache_dir.glob(pattern))


def summarize_cache_exact_flags(
    cache_dir: Path,
    selected_stages: List[str],
    recursive: bool,
) -> Dict[str, Any]:
    paths = scan_cache_dir(cache_dir, recursive=recursive)

    stage_flag_counts: Dict[str, Counter[str]] = {
        s: Counter() for s in selected_stages
    }
    stage_total_flags: Dict[str, int] = {s: 0 for s in selected_stages}
    stage_num_files: Dict[str, int] = {s: 0 for s in selected_stages}

    all_flag_ids = set()
    per_file_rows: List[Dict[str, Any]] = []
    skipped_files: List[Dict[str, Any]] = []

    for path in paths:
        try:
            data = load_json(path)
        except Exception as e:
            skipped_files.append({"file": str(path), "reason": f"json_read_error: {e}"})
            continue

        stage = extract_stage_number(data, path)
        if stage is None:
            skipped_files.append({"file": str(path), "reason": "stage_not_found"})
            continue

        if stage not in selected_stages:
            continue

        qid = extract_qid(data, path)
        flags = extract_stage_flags(data)

        stage_num_files[stage] += 1

        row_counter = Counter()
        for item in flags:
            flag_id = item["flag"]
            stage_flag_counts[stage][flag_id] += 1
            stage_total_flags[stage] += 1
            row_counter[flag_id] += 1
            all_flag_ids.add(flag_id)

        per_file_rows.append(
            {
                "qid": qid,
                "stage": stage,
                "file": str(path),
                "num_flags": len(flags),
                "flag_counts": dict(sorted(row_counter.items(), key=lambda kv: sort_flag_key(kv[0]))),
            }
        )

    ordered_flag_ids = sorted(all_flag_ids, key=sort_flag_key)

    stage_flag_rates: Dict[str, Dict[str, float]] = {}
    for stage in selected_stages:
        total = stage_total_flags[stage]
        stage_flag_rates[stage] = {
            flag_id: (stage_flag_counts[stage][flag_id] / total if total else 0.0)
            for flag_id in ordered_flag_ids
        }

    return {
        "cache_dir": str(cache_dir),
        "selected_stages": selected_stages,
        "num_json_files_seen": len(paths),
        "stage_num_files": stage_num_files,
        "stage_total_flags": stage_total_flags,
        "ordered_flag_ids": ordered_flag_ids,
        "stage_exact_flag_counts": {
            stage: {
                flag_id: int(stage_flag_counts[stage][flag_id])
                for flag_id in ordered_flag_ids
            }
            for stage in selected_stages
        },
        "stage_exact_flag_rates": stage_flag_rates,
        "per_file_rows": per_file_rows,
        "skipped_files": skipped_files,
    }


def save_stage_csv(summary: Dict[str, Any], output_dir: Path) -> None:
    out_path = output_dir / "stage_exact_flag_decomposition.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ordered_flag_ids = summary["ordered_flag_ids"]

    fieldnames = ["stage", "num_files", "total_flags"]
    fieldnames += [f"count_{flag_id}" for flag_id in ordered_flag_ids]
    fieldnames += [f"rate_{flag_id}" for flag_id in ordered_flag_ids]

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for stage in summary["selected_stages"]:
            row = {
                "stage": stage,
                "num_files": summary["stage_num_files"][stage],
                "total_flags": summary["stage_total_flags"][stage],
            }
            for flag_id in ordered_flag_ids:
                row[f"count_{flag_id}"] = summary["stage_exact_flag_counts"][stage][flag_id]
                row[f"rate_{flag_id}"] = summary["stage_exact_flag_rates"][stage][flag_id]
            writer.writerow(row)


def plot_stage_stacked_bar_exact_flags(
    summary: Dict[str, Any],
    output_dir: Path,
    plot_mode: str,
    title: str,
) -> None:
    stages = summary["selected_stages"]
    ordered_flag_ids = summary["ordered_flag_ids"]

    if plot_mode == "count":
        data_by_flag = {
            flag_id: [summary["stage_exact_flag_counts"][stage][flag_id] for stage in stages]
            for flag_id in ordered_flag_ids
        }
        ylabel = "Flag count"
        ymax = None
    else:
        data_by_flag = {
            flag_id: [summary["stage_exact_flag_rates"][stage][flag_id] for stage in stages]
            for flag_id in ordered_flag_ids
        }
        ylabel = "Proportion"
        ymax = 1.0

    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    bottoms = [0.0] * len(stages)

    for flag_id in ordered_flag_ids:
        values = data_by_flag[flag_id]
        ax.bar(stages, values, bottom=bottoms, label=flag_id)
        bottoms = [b + v for b, v in zip(bottoms, values)]

    ax.set_title(title)
    ax.set_xlabel("Stage")
    ax.set_ylabel(ylabel)

    if ymax is not None:
        ax.set_ylim(0.0, ymax)

    for i, stage in enumerate(stages):
        total_flags = summary["stage_total_flags"][stage]
        y = bottoms[i]
        ax.text(i, y, f"n={total_flags}", ha="center", va="bottom")

    ax.legend(
        title="Exact flag id",
        bbox_to_anchor=(1.02, 1.0),
        loc="upper left",
        borderaxespad=0.0,
    )

    fig.tight_layout()
    fig.savefig(output_dir / "stage_exact_flag_decomposition.png", dpi=200, bbox_inches="tight")
    fig.savefig(output_dir / "stage_exact_flag_decomposition.pdf", bbox_inches="tight")
    plt.close(fig)


def print_summary(summary: Dict[str, Any]) -> None:
    print("=" * 80)
    print(f"cache_dir: {summary['cache_dir']}")
    print(f"selected_stages: {summary['selected_stages']}")
    print(f"num_json_files_seen: {summary['num_json_files_seen']}")
    print("stage_total_flags:")
    for s in summary["selected_stages"]:
        print(f"  stage {s}: {summary['stage_total_flags'][s]}")
    print("stage_exact_flag_counts:")
    for s in summary["selected_stages"]:
        print(f"  stage {s}: {summary['stage_exact_flag_counts'][s]}")


def main() -> int:
    args = parse_args()

    selected_stages = parse_stage_set(args.stages)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = summarize_cache_exact_flags(
        cache_dir=Path(args.cache_dir),
        selected_stages=selected_stages,
        recursive=args.recursive,
    )

    plot_stage_stacked_bar_exact_flags(
        summary=summary,
        output_dir=output_dir,
        plot_mode=args.plot_mode,
        title=f"{args.plot_title} ({args.label})",
    )

    dump_json(summary, output_dir / "stage_exact_flag_decomposition.json")
    save_stage_csv(summary, output_dir)

    print_summary(summary)

    if args.pretty_json:
        print("=" * 80)
        print(json.dumps(summary, ensure_ascii=False, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())