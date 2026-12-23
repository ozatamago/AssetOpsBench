#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


LAYER_PRIORITY = [
    "node_fma",
    "handoff_payload",
    "handoff_usage",
    "verifier_miss",
    "aggregation_loss",
    "diagnosis_to_recovery",
    "recovery_execution",
]

FLAG_PRIORITY = {
    "1.1": 10,
    "1.6": 20,
    "2.4": 30,
    "2.5": 40,
    "2.6": 50,
    "3.1": 60,
    "3.2": 70,
    "3.3": 80,
    "3.4": 90,
    "3.5": 100,
    "3.6": 110,
    "4.1": 120,
    "4.2": 130,
    "4.3": 140,
}

OUTPUT_FIELDS = [
    "q_id",
    "final_outcome",
    "first_structural_break_stage",
    "first_structural_break_node",
    "first_structural_break_mode",
    "propagation_present",
    "verification_present",
    "verification_failure_present",
    "recovery_present",
    "diagnosis_to_recovery_handoff_failure_present",
    "failed_recovery_present",
    "dominant_bottleneck_stage",
]


def debug(msg: str, enabled: bool) -> None:
    if enabled:
        print(f"[DEBUG] {msg}", file=sys.stderr)


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_qid(data: Dict[str, Any], input_path: Path) -> str:
    if "qid" in data:
        return str(data["qid"])

    name = input_path.stem
    m = re.search(r"Q(\d+)", name)
    if m:
        return m.group(1)

    return "unknown"


def get_flags_by_layer(data: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    raw = data.get("flags_by_layer", {})
    if not isinstance(raw, dict):
        return {}

    out: Dict[str, List[Dict[str, Any]]] = {}
    for k, v in raw.items():
        out[str(k)] = v if isinstance(v, list) else []
    return out


def subject_sort_key(subject: str) -> Tuple[int, int]:
    if not subject:
        return (999, 999999)

    s = subject.strip()

    m = re.fullmatch(r"S(\d+)", s)
    if m:
        return (0, int(m.group(1)))

    m = re.fullmatch(r"V_S(\d+)", s)
    if m:
        return (1, int(m.group(1)))

    m = re.fullmatch(r"R_S(\d+)", s)
    if m:
        return (2, int(m.group(1)))

    return (999, 999999)


def flag_priority(flag: str) -> int:
    return FLAG_PRIORITY.get(str(flag), 9999)


def pick_first_flag_in_layer(flags: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not flags:
        return None

    return sorted(
        flags,
        key=lambda x: (
            subject_sort_key(str(x.get("subject", ""))),
            flag_priority(str(x.get("flag", ""))),
            str(x.get("flag", "")),
        ),
    )[0]


def get_first_structural_break(
    flags_by_layer: Dict[str, List[Dict[str, Any]]]
) -> Tuple[str, str, str]:
    for layer in LAYER_PRIORITY:
        flags = flags_by_layer.get(layer, [])
        if not flags:
            continue

        best = pick_first_flag_in_layer(flags)
        if best is None:
            continue

        return (
            layer,
            str(best.get("subject", "none")),
            str(best.get("flag", "none")),
        )

    return ("none", "none", "none")


def propagation_present(flags_by_layer: Dict[str, List[Dict[str, Any]]]) -> bool:
    first_stage = "none"
    for layer in LAYER_PRIORITY:
        if flags_by_layer.get(layer):
            first_stage = layer
            break

    if first_stage == "none":
        return False

    first_idx = LAYER_PRIORITY.index(first_stage)
    for later_layer in LAYER_PRIORITY[first_idx + 1 :]:
        if flags_by_layer.get(later_layer):
            return True
    return False


def infer_verification_present(data: Dict[str, Any], input_path: Path) -> bool:
    all_flags = data.get("all_flags", [])
    if isinstance(all_flags, list):
        for item in all_flags:
            if isinstance(item, dict):
                subject = str(item.get("subject", ""))
                if subject.startswith("V_"):
                    return True

    joined = f"{input_path} {data.get('trajectory_path', '')}".lower()
    return "oracle_verify" in joined


def infer_recovery_present(data: Dict[str, Any], input_path: Path) -> bool:
    all_flags = data.get("all_flags", [])
    if isinstance(all_flags, list):
        for item in all_flags:
            if isinstance(item, dict):
                subject = str(item.get("subject", ""))
                if subject.startswith("R_"):
                    return True

    joined = f"{input_path} {data.get('trajectory_path', '')}".lower()
    return "oracle_verify_recovery" in joined


def verification_failure_present(flags_by_layer: Dict[str, List[Dict[str, Any]]]) -> bool:
    return bool(flags_by_layer.get("verifier_miss")) or bool(flags_by_layer.get("aggregation_loss"))


def diagnosis_to_recovery_handoff_failure_present(
    flags_by_layer: Dict[str, List[Dict[str, Any]]]
) -> bool:
    return bool(flags_by_layer.get("diagnosis_to_recovery"))


def failed_recovery_present(flags_by_layer: Dict[str, List[Dict[str, Any]]]) -> bool:
    return bool(flags_by_layer.get("recovery_execution"))


def dominant_bottleneck_stage(flags_by_layer: Dict[str, List[Dict[str, Any]]]) -> str:
    best_layer = "none"
    best_count = 0
    for layer in LAYER_PRIORITY:
        count = len(flags_by_layer.get(layer, []))
        if count > best_count:
            best_count = count
            best_layer = layer
    return best_layer if best_count > 0 else "none"


def _map_container_track1_result_to_local(
    traj_path_str: str,
    track1_result_root: Optional[Path],
    debug_mode: bool,
) -> Optional[Path]:
    if track1_result_root is None:
        return None

    prefix = "/home/track1_result/"
    if traj_path_str.startswith(prefix):
        rel = traj_path_str[len(prefix):]
        candidate = track1_result_root / rel
        debug(f"mapped container path to local path: {candidate}", debug_mode)
        if candidate.exists():
            debug(f"trajectory found by track1_result_root mapping: {candidate}", debug_mode)
            return candidate

    return None


def resolve_trajectory_path(
    input_path: Path,
    traj_path_str: str,
    track1_result_root: Optional[Path],
    debug_mode: bool,
) -> Optional[Path]:
    if not traj_path_str:
        debug("trajectory_path is empty", debug_mode)
        return None

    debug(f"raw trajectory_path in JSON = {traj_path_str}", debug_mode)

    given = Path(traj_path_str)
    if given.exists():
        debug(f"trajectory found directly: {given}", debug_mode)
        return given

    mapped = _map_container_track1_result_to_local(
        traj_path_str,
        track1_result_root,
        debug_mode,
    )
    if mapped is not None:
        return mapped

    fname = given.name
    if not fname:
        debug("trajectory filename is empty", debug_mode)
        return None

    debug(f"trajectory filename = {fname}", debug_mode)

    search_roots = [input_path.parent]
    search_roots.extend(input_path.parents)

    if track1_result_root is not None:
        search_roots.insert(0, track1_result_root)

    seen = set()
    unique_roots: List[Path] = []
    for root in search_roots:
        if root not in seen:
            unique_roots.append(root)
            seen.add(root)

    for root in unique_roots:
        candidate = root / fname
        debug(f"try candidate: {candidate}", debug_mode)
        if candidate.exists():
            debug(f"trajectory found by sibling search: {candidate}", debug_mode)
            return candidate

    if track1_result_root is not None and track1_result_root.exists():
        debug(f"rglob under track1_result_root: {track1_result_root}", debug_mode)
        matches = list(track1_result_root.rglob(fname))
        if matches:
            debug(f"trajectory found by rglob(track1_result_root): {matches[0]}", debug_mode)
            return matches[0]

    for root in unique_roots[:4]:
        debug(f"rglob under: {root}", debug_mode)
        matches = list(root.rglob(fname))
        if matches:
            debug(f"trajectory found by fallback rglob: {matches[0]}", debug_mode)
            return matches[0]

    debug("trajectory file could not be resolved", debug_mode)
    return None


def _find_first_value(obj: Any, candidate_keys: List[str]) -> Optional[Any]:
    if isinstance(obj, dict):
        for key in candidate_keys:
            if key in obj and obj[key] is not None:
                return obj[key]
        for v in obj.values():
            found = _find_first_value(v, candidate_keys)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = _find_first_value(item, candidate_keys)
            if found is not None:
                return found
    return None


def normalize_outcome(value: Any) -> str:
    if value is None:
        return "unknown"

    s = str(value).strip()
    mapping = {
        "a": "Accomplished",
        "accomplished": "Accomplished",
        "p": "Partially",
        "partially": "Partially",
        "partial": "Partially",
        "n": "Not",
        "not": "Not",
        "e": "Error",
        "error": "Error",
    }
    return mapping.get(s.lower(), s if s else "unknown")


def guess_final_outcome_from_trajectory(
    traj_data: Dict[str, Any],
    debug_mode: bool,
) -> str:
    candidate_keys = [
        "final_outcome",
        "trajectory_outcome",
        "outcome",
        "review_label",
        "status",
        "final_status",
        "overall_status",
        "result",
        "label",
    ]

    debug(f"trajectory top-level keys = {list(traj_data.keys())}", debug_mode)

    found = _find_first_value(traj_data, candidate_keys)
    debug(f"raw outcome candidate from trajectory = {found}", debug_mode)

    if found is not None:
        return normalize_outcome(found)

    return "unknown"


def guess_final_outcome(
    data: Dict[str, Any],
    input_path: Path,
    track1_result_root: Optional[Path],
    debug_mode: bool,
) -> str:
    candidate_keys = [
        "final_outcome",
        "trajectory_outcome",
        "outcome",
        "review_label",
        "status",
    ]
    for key in candidate_keys:
        if key in data and data[key] is not None:
            debug(f"final outcome found in fma json: key={key}, value={data[key]}", debug_mode)
            return normalize_outcome(data[key])

    traj_path_str = str(data.get("trajectory_path", ""))
    traj_path = resolve_trajectory_path(
        input_path=input_path,
        traj_path_str=traj_path_str,
        track1_result_root=track1_result_root,
        debug_mode=debug_mode,
    )
    if traj_path is None:
        return "unknown"

    try:
        traj_data = load_json(traj_path)
    except Exception as e:
        debug(f"failed to load trajectory json: {e}", debug_mode)
        return "unknown"

    return guess_final_outcome_from_trajectory(traj_data, debug_mode)


def build_row(
    input_path: Path,
    track1_result_root: Optional[Path],
    debug_mode: bool,
) -> Dict[str, Any]:
    data = load_json(input_path)
    flags_by_layer = get_flags_by_layer(data)

    first_stage, first_node, first_mode = get_first_structural_break(flags_by_layer)

    row = {
        "q_id": get_qid(data, input_path),
        "final_outcome": guess_final_outcome(
            data=data,
            input_path=input_path,
            track1_result_root=track1_result_root,
            debug_mode=debug_mode,
        ),
        "first_structural_break_stage": first_stage,
        "first_structural_break_node": first_node,
        "first_structural_break_mode": first_mode,
        "propagation_present": propagation_present(flags_by_layer),
        "verification_present": infer_verification_present(data, input_path),
        "verification_failure_present": verification_failure_present(flags_by_layer),
        "recovery_present": infer_recovery_present(data, input_path),
        "diagnosis_to_recovery_handoff_failure_present": (
            diagnosis_to_recovery_handoff_failure_present(flags_by_layer)
        ),
        "failed_recovery_present": failed_recovery_present(flags_by_layer),
        "dominant_bottleneck_stage": dominant_bottleneck_stage(flags_by_layer),
    }
    return row


def collect_input_files(input_dir: Path, recursive: bool, debug_mode: bool) -> List[Path]:
    pattern = "**/fma_flags_Q*.json" if recursive else "fma_flags_Q*.json"
    debug(f"collect pattern = {pattern}", debug_mode)

    files = sorted(input_dir.glob(pattern))
    debug(f"num matched files = {len(files)}", debug_mode)
    return [p for p in files if p.is_file()]


def write_rows(rows: List[Dict[str, Any]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build trajectory-level summary rows from multiple FMA flags JSON files."
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        required=True,
        help="Directory containing fma_flags_Q*.json files.",
    )
    parser.add_argument(
        "--output_csv",
        type=Path,
        required=True,
        help="Output CSV path.",
    )
    parser.add_argument(
        "--track1_result_root",
        type=Path,
        default=None,
        help="Local path corresponding to /home/track1_result in the JSON.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search input_dir recursively.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print debug information to stderr.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {args.input_dir}")
    if not args.input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {args.input_dir}")

    files = collect_input_files(args.input_dir, args.recursive, args.debug)
    if not files:
        raise FileNotFoundError(
            f"No files matched fma_flags_Q*.json under: {args.input_dir}"
        )

    rows: List[Dict[str, Any]] = []
    for path in files:
        try:
            row = build_row(
                input_path=path,
                track1_result_root=args.track1_result_root,
                debug_mode=args.debug,
            )
            rows.append(row)
        except Exception as e:
            debug(f"failed to process {path}: {e}", args.debug)

    rows.sort(key=lambda r: (int(r["q_id"]) if str(r["q_id"]).isdigit() else 10**18))

    write_rows(rows, args.output_csv)

    print(f"Wrote {len(rows)} rows to: {args.output_csv}")


if __name__ == "__main__":
    main()