#!/usr/bin/env python3
import csv
import json
import re
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
from textwrap import fill

import pickle
import pandas as pd

# =========================
# Settings
# =========================

OUT_ROOT = Path(
    "/Users/yusuke/Desktop/Program/codabench/AssetOpsBench/benchmark/cods_track1/track1_result/trajfm_outputs"
)

RUNS = {
    "REACT_CD_NOVERIFY": OUT_ROOT / "react_cd_no_verify" / "work",
    "REACT_CD_ORACLE_VERIFY_RECOVERY": OUT_ROOT / "react_cd_oracle_verify_recovery" / "work",
    # 必要なら追加
    "BASE": OUT_ROOT / "base_new" / "work",
}

FIG_OUT = OUT_ROOT / "comparison_figures"
CSV_OUT = OUT_ROOT / "comparison_csv"
FIG_OUT.mkdir(parents=True, exist_ok=True)
CSV_OUT.mkdir(parents=True, exist_ok=True)

FAILURE_MODE_LABELS = [
    "1.1 Disobey Task Specification",
    "1.2 Disobey Role Specification",
    "1.3 Step Repetition",
    "1.4 Loss of Conversation History",
    "1.5 Unaware of Termination Conditions",
    "2.1 Conversation Reset",
    "2.2 Fail to Ask for Clarification",
    "2.3 Task Derailment",
    "2.4 Information Withholding",
    "2.5 Ignored Other Agent's Input",
    "2.6 Action-Reasoning Mismatch",
    "3.1 Premature Termination",
    "3.2 No or Incorrect Verification",
    "3.3 Weak Verification",
]

ID_TO_LABEL = {x.split()[0]: x for x in FAILURE_MODE_LABELS}

QID_PATTERNS = [
    re.compile(r"Q_(\d+)"),
    re.compile(r"qid[_\-:]?(\d+)", re.IGNORECASE),
    re.compile(r"^(\d+)$"),
]

FAILURE_ID_RE = re.compile(r"\b([123]\.\d)\b")


# =========================
# Small utilities
# =========================

def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def group_rows_by_key(rows: list[dict], key: str) -> dict[str, list[dict]]:
    out = defaultdict(list)
    for row in rows:
        out[row[key]].append(row)
    return dict(out)


# =========================
# Loading utilities
# =========================

def infer_qid_from_path(path: Path) -> str | None:
    stem = path.stem
    for pat in QID_PATTERNS:
        m = pat.search(stem)
        if m:
            return m.group(1)
    return None


def infer_qid_from_obj(obj) -> str | None:
    if isinstance(obj, dict):
        for key in ["qid", "question_id", "utterance_id", "trajectory_id", "id"]:
            if key in obj and obj[key] is not None:
                s = str(obj[key])
                m = re.search(r"\d+", s)
                if m:
                    return m.group(0)

        for key in ["trajectory_path", "path", "file", "filename"]:
            if key in obj and obj[key]:
                m = re.search(r"Q_(\d+)", str(obj[key]))
                if m:
                    return m.group(1)

    return None


def collect_failure_ids(obj) -> set[str]:
    found = set()

    if isinstance(obj, dict):
        for k, v in obj.items():
            for text in [str(k)]:
                for m in FAILURE_ID_RE.findall(text):
                    if m in ID_TO_LABEL:
                        found.add(m)
            found |= collect_failure_ids(v)

    elif isinstance(obj, list):
        for item in obj:
            found |= collect_failure_ids(item)

    elif isinstance(obj, str):
        for m in FAILURE_ID_RE.findall(obj):
            if m in ID_TO_LABEL:
                found.add(m)

        low = obj.lower()
        for fid, label in ID_TO_LABEL.items():
            label_body = " ".join(label.split()[1:]).lower()
            if label_body in low:
                found.add(fid)

    return found


def load_object(path: Path):

    print(f"[DEBUG] loading file: {path}")

    suffix = path.suffix.lower()

    # =========================
    # JSON
    # =========================
    if suffix == ".json":

        try:
            with path.open("r", encoding="utf-8") as f:
                obj = json.load(f)

            print(f"[DEBUG] loaded json successfully")
            return obj

        except Exception as e:
            print(f"[DEBUG] json load failed")
            print(f"[DEBUG] error type = {type(e).__name__}")
            print(f"[DEBUG] error = {e}")

            return None

    # =========================
    # Pickle
    # =========================
    elif suffix in [".pkl", ".pickle"]:

        try:
            with path.open("rb") as f:
                obj = pickle.load(f)

            print(f"[DEBUG] loaded pickle successfully")
            print(f"[DEBUG] top-level type = {type(obj).__name__}")
            import pprint

            print("[DEBUG] object preview:")
            pprint.pprint(obj, depth=3, compact=False)

            if isinstance(obj, dict):
                print(f"[DEBUG] dict keys = {list(obj.keys())[:30]}")

            elif isinstance(obj, list):
                print(f"[DEBUG] list length = {len(obj)}")

            return obj

        except Exception as e:
            print(f"[DEBUG] pickle load failed")
            print(f"[DEBUG] error type = {type(e).__name__}")
            print(f"[DEBUG] error = {e}")

            return None

    else:
        print(f"[DEBUG] unsupported suffix = {suffix}")
        return None


def load_run_flags(workdir: Path) -> dict[str, set[str]]:
    if not workdir.exists():
        raise FileNotFoundError(f"workdir not found: {workdir}")

    qid_to_flags = defaultdict(set)
    all_paths = []

    for ext in ["*.json", "*.pkl", "*.pickle"]:
        all_paths.extend(workdir.rglob(ext))

    all_paths = sorted(workdir.rglob("combined_*.pkl"))

    if not all_paths:
        all_paths = []
        for ext in ["*.json", "*.pkl", "*.pickle"]:
            all_paths.extend(workdir.rglob(ext))
        all_paths = sorted(all_paths)

    print(f"[DEBUG] num candidate files = {len(all_paths)}")

    for idx, p in enumerate(all_paths[:20]):
        print(f"[DEBUG] file[{idx}] = {p}")

    for path in all_paths:
        obj = load_object(path)
        # =========================
        # pandas DataFrame
        # =========================
        if isinstance(obj, pd.DataFrame):
            print(f"[DEBUG] detected DataFrame: shape={obj.shape}")
            print(f"[DEBUG] columns={list(obj.columns)}")

            if obj.empty:
                print("[DEBUG] DataFrame is empty, skipping")
                continue

            # failure mode列として実際に存在する列だけ使う
            failure_cols = [label for label in FAILURE_MODE_LABELS if label in obj.columns]
            print(f"[DEBUG] detected failure columns = {failure_cols}")

            # qid列候補
            qid_col = None
            for candidate in ["ut_id", "qid", "question_id", "utterance_id", "id"]:
                if candidate in obj.columns:
                    qid_col = candidate
                    break

            print(f"[DEBUG] selected qid_col = {qid_col}")

            if qid_col is None:
                print("[DEBUG] No qid-like column found in DataFrame, skipping")
                continue

            # 行ごとに取り出す
            for row_idx, row in enumerate(obj.to_dict(orient="records")):
                qid_raw = row.get(qid_col)

                if qid_raw is None:
                    print(f"[DEBUG] row {row_idx}: qid is None, skipping")
                    continue

                qid = str(qid_raw)
                m = re.search(r"\d+", qid)
                if m:
                    qid = m.group(0)

                flags = set()
                for col in failure_cols:
                    val = row.get(col, False)

                    # pandas / numpy bool を含めて真偽判定
                    if bool(val):
                        fid = col.split()[0]
                        flags.add(fid)

                print(f"[DEBUG] row {row_idx}: qid={qid}, flags={sorted(flags)}")

                qid_to_flags[qid] |= flags

            continue
        if obj is None:
            continue

        if isinstance(obj, list):
            for item in obj:
                qid = infer_qid_from_obj(item) or infer_qid_from_path(path)
                if qid is None:
                    continue
                qid_to_flags[qid] |= collect_failure_ids(item)

        elif isinstance(obj, dict):
            expanded = False
            for key in ["records", "results", "data", "items", "trajectories"]:
                if key in obj and isinstance(obj[key], list):
                    for item in obj[key]:
                        qid = infer_qid_from_obj(item) or infer_qid_from_path(path)
                        if qid is None:
                            continue
                        qid_to_flags[qid] |= collect_failure_ids(item)
                    expanded = True

            if expanded:
                continue

            qid = infer_qid_from_obj(obj) or infer_qid_from_path(path)
            if qid is None:
                continue
            qid_to_flags[qid] |= collect_failure_ids(obj)

    return dict(qid_to_flags)


# =========================
# Metrics
# =========================

def summarize_counts(
    run_flags: dict[str, dict[str, set[str]]],
    restrict_qids: set[str] | None = None,
) -> list[dict]:
    rows = []

    for run_name, qid_to_flags in run_flags.items():
        qids = set(qid_to_flags.keys()) if restrict_qids is None else (set(qid_to_flags.keys()) & restrict_qids)
        denom = len(qids)

        for label in FAILURE_MODE_LABELS:
            fid = label.split()[0]
            count = sum(1 for qid in qids if fid in qid_to_flags.get(qid, set()))
            percent = 100.0 * count / denom if denom > 0 else 0.0

            rows.append({
                "run": run_name,
                "failure_mode_id": fid,
                "failure_mode": label,
                "trajectory_count_denominator": denom,
                "count": count,
                "percent": f"{percent:.6f}",
            })

    return rows


def summarize_category_from_flags(
    run_flags: dict[str, dict[str, set[str]]],
    restrict_qids: set[str] | None = None,
) -> list[dict]:
    category_defs = {
        "1.x Spec/State": {"1.1", "1.2", "1.3", "1.4", "1.5"},
        "2.x Interaction": {"2.1", "2.2", "2.3", "2.4", "2.5", "2.6"},
        "3.x Verification/Completion": {"3.1", "3.2", "3.3"},
    }

    rows = []
    for run_name, qid_to_flags in run_flags.items():
        qids = set(qid_to_flags.keys()) if restrict_qids is None else (set(qid_to_flags.keys()) & restrict_qids)
        denom = len(qids)

        for cat_name, fids in category_defs.items():
            count = sum(
                1 for qid in qids
                if len(qid_to_flags.get(qid, set()) & fids) > 0
            )
            percent = 100.0 * count / denom if denom > 0 else 0.0

            rows.append({
                "run": run_name,
                "category": cat_name,
                "trajectory_count_denominator": denom,
                "count": count,
                "percent": f"{percent:.6f}",
            })

    return rows


def summarize_overlap_by_run(run_flags: dict[str, dict[str, set[str]]], overlap_qids: set[str]) -> list[dict]:
    rows = []
    for run_name, qid_to_flags in run_flags.items():
        run_qids = set(qid_to_flags.keys())
        rows.append({
            "run": run_name,
            "num_trajectories": len(run_qids),
            "num_overlap_trajectories": len(run_qids & overlap_qids),
        })
    return rows


# =========================
# Plotting helpers
# =========================

def rows_to_run_label_matrix(rows: list[dict], label_key: str, value_key: str) -> dict[str, dict[str, float]]:
    out = defaultdict(dict)
    for row in rows:
        out[row["run"]][row[label_key]] = float(row[value_key])
    return dict(out)


def make_grouped_barh(rows: list[dict], title: str, out_path: Path):
    runs = list(RUNS.keys())
    labels = FAILURE_MODE_LABELS
    wrapped_labels = [fill(lbl, width=34) for lbl in labels]

    matrix = rows_to_run_label_matrix(rows, "failure_mode", "percent")

    y = np.arange(len(labels))
    h = 0.72 / max(len(runs), 1)

    fig, ax = plt.subplots(figsize=(13.0, 10.0))

    max_val = 0.0
    for j, run in enumerate(runs):
        values = [matrix.get(run, {}).get(label, 0.0) for label in labels]
        max_val = max(max_val, max(values) if values else 0.0)

        offset = (j - (len(runs) - 1) / 2) * h
        ax.barh(y + offset, values, height=h, label=run, edgecolor="none", alpha=0.94)

    ax.set_yticks(y)
    ax.set_yticklabels(wrapped_labels, fontsize=12)
    ax.invert_yaxis()
    ax.set_xlabel("Failure incidence rate (%)", fontsize=14)
    ax.set_title(title, fontsize=15)
    ax.set_xlim(0, max(5, max_val * 1.15))
    ax.legend(loc="upper center", ncol=max(1, len(runs)), frameon=False, fontsize=11)
    ax.grid(axis="x", alpha=0.22)

    for sep in [4.5, 10.5]:
        ax.axhline(sep, linewidth=1.0, color="gray", alpha=0.6)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def make_category_bar(rows: list[dict], title: str, out_path: Path):
    runs = list(RUNS.keys())
    cats = ["1.x Spec/State", "2.x Interaction", "3.x Verification/Completion"]

    matrix = rows_to_run_label_matrix(rows, "category", "percent")

    x = np.arange(len(cats))
    w = 0.72 / max(len(runs), 1)

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    max_val = 0.0

    for j, run in enumerate(runs):
        values = [matrix.get(run, {}).get(cat, 0.0) for cat in cats]
        max_val = max(max_val, max(values) if values else 0.0)

        offset = (j - (len(runs) - 1) / 2) * w
        ax.bar(x + offset, values, width=w, label=run, edgecolor="none", alpha=0.94)

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=13)
    ax.set_ylabel("Failure incidence rate (%)", fontsize=14)
    ax.set_title(title, fontsize=15)
    ax.set_ylim(0, max(5, max_val * 1.15))
    ax.legend(loc="upper center", ncol=max(1, len(runs)), frameon=False, fontsize=10)
    ax.grid(axis="y", alpha=0.22)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


# =========================
# Main
# =========================

def main():
    run_flags = {}

    for run_name, workdir in RUNS.items():
        qid_to_flags = load_run_flags(workdir)
        run_flags[run_name] = qid_to_flags
        print(f"{run_name}: loaded {len(qid_to_flags)} trajectories from {workdir}")

    qid_sets = [set(x.keys()) for x in run_flags.values()]
    overlap_qids = set.intersection(*qid_sets) if qid_sets else set()
    print(f"overlap trajectories: {len(overlap_qids)}")

    # raw all trajectories
    raw_rows = summarize_counts(run_flags, restrict_qids=None)
    write_csv(
        CSV_OUT / "failure_mode_counts_raw_all_trajectories.csv",
        raw_rows,
        ["run", "failure_mode_id", "failure_mode", "trajectory_count_denominator", "count", "percent"],
    )

    raw_cat_rows = summarize_category_from_flags(run_flags, restrict_qids=None)
    write_csv(
        CSV_OUT / "category_counts_raw_all_trajectories.csv",
        raw_cat_rows,
        ["run", "category", "trajectory_count_denominator", "count", "percent"],
    )

    make_grouped_barh(
        raw_rows,
        title="Failure mode incidence, all trajectories",
        out_path=FIG_OUT / "failure_mode_rate_all_trajectories",
    )

    make_category_bar(
        raw_cat_rows,
        title="Category-level failure incidence, all trajectories",
        out_path=FIG_OUT / "category_rate_all_trajectories",
    )

    # overlap only
    overlap_rows = summarize_counts(run_flags, restrict_qids=overlap_qids)
    write_csv(
        CSV_OUT / "failure_mode_counts_overlap_trajectories.csv",
        overlap_rows,
        ["run", "failure_mode_id", "failure_mode", "trajectory_count_denominator", "count", "percent"],
    )

    overlap_cat_rows = summarize_category_from_flags(run_flags, restrict_qids=overlap_qids)
    write_csv(
        CSV_OUT / "category_counts_overlap_trajectories.csv",
        overlap_cat_rows,
        ["run", "category", "trajectory_count_denominator", "count", "percent"],
    )

    make_grouped_barh(
        overlap_rows,
        title="Failure mode incidence, overlapping trajectories only",
        out_path=FIG_OUT / "failure_mode_rate_overlap_trajectories",
    )

    make_category_bar(
        overlap_cat_rows,
        title="Category-level failure incidence, overlapping trajectories only",
        out_path=FIG_OUT / "category_rate_overlap_trajectories",
    )

    # coverage summary
    coverage_rows = summarize_overlap_by_run(run_flags, overlap_qids)
    write_csv(
        CSV_OUT / "trajectory_coverage_summary.csv",
        coverage_rows,
        ["run", "num_trajectories", "num_overlap_trajectories"],
    )

    with (CSV_OUT / "overlap_qids.txt").open("w", encoding="utf-8") as f:
        for qid in sorted(overlap_qids, key=lambda x: int(x) if x.isdigit() else x):
            f.write(f"{qid}\n")

    print("Saved CSV files to:", CSV_OUT)
    print("Saved figures to:", FIG_OUT)


if __name__ == "__main__":
    main()