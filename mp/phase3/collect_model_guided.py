#!/usr/bin/env python3
"""Build a schema-v3 manifest of model-guided, path-connected segments.

The collector traces the live LLVM pipeline, computes the cheap deployable
boundary feature set for every pass interval, applies the saved cross-fitted
Phase 3 model, and freezes complete candidate paths before any new validation
is run.  Previously measured intervals may support a planned path but are not
emitted again; the manifest contains only the missing union needed to evaluate
the accepted paths.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
PHASE2 = ROOT / "mp" / "phase2"
PHASE3 = ROOT / "mp" / "phase3"
sys.path.insert(0, str(PHASE2))
sys.path.insert(0, str(PHASE3))

from collect_live import (  # noqa: E402
    PROFILE_METHOD,
    SCHEMA_VERSION,
    SNAPSHOT_METHOD,
    append_jsonl,
    change_summary,
    cumulative_change_features,
    discover_function_name,
    file_sha256,
    flatten_boundary_features,
    load_excluded_segments,
    load_function_paths,
    pair_sections,
    parse_sections,
    profile_trace_identity,
    stored_path,
    text_sha256,
    tool_output,
    write_snapshot,
)
from cutpoint_heuristic import (  # noqa: E402
    SegmentModel,
    grouped_folds,
)
from phase2_common import (  # noqa: E402
    DESTIVA_CUTPOINT_HEURISTICS,
    heuristic_segments,
    read_jsonl,
    segment_features,
    segment_id,
    stable_order_key,
)


SELECTION_POLICY = "model_guided_path_v1"
DEFAULT_MODEL = "learned_boundary"
DEFAULT_MAX_NEW = 12
DEFAULT_MAX_PATH_SEGMENTS = 8
DEFAULT_PREDICTION_BATCH_SIZE = 512
LAGRANGE_MULTIPLIERS = (
    0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1,
    3e-1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1e3,
    3e3, 1e4, 1e5, 1e6,
)


def model_record_sha256(record: dict[str, object]) -> str:
    return text_sha256(json.dumps(record, sort_keys=True) + "\n")


def load_model_records(
    models_path: Path, evaluation_metadata_path: Path, model_name: str,
    functions: Sequence[str],
) -> tuple[dict[str, tuple[int, SegmentModel, str]], dict[str, object]]:
    """Return the cross-fitted model, fold, and record digest per function."""
    models = json.loads(models_path.read_text())
    evaluation = json.loads(evaluation_metadata_path.read_text())
    expected_model_hash = evaluation.get("output_sha256", {}).get(models_path.name)
    if expected_model_hash != file_sha256(models_path):
        raise ValueError("models.json does not match evaluation metadata")
    if not evaluation.get("complete") or evaluation.get("functions") != len(functions):
        raise ValueError("model evaluation function count does not match exclusion cohort")
    folds = int(evaluation["folds"])
    seed = int(evaluation["seed"])
    assignment_rows = [
        {"benchmark": Path(function).parts[0], "relative_ir": function}
        for function in functions
    ]
    assignment = grouped_folds(assignment_rows, folds, seed)
    records = {
        int(record["fold"]): record
        for record in models.get("cross_fitted_models", [])
        if record.get("model") == model_name
    }
    if set(records) != set(range(folds)):
        raise ValueError(f"missing cross-fitted {model_name} records")
    loaded = {
        function: (
            assignment[function],
            SegmentModel.from_metadata(records[assignment[function]]),
            model_record_sha256(records[assignment[function]]),
        )
        for function in functions
    }
    provenance = {
        "model_name": model_name,
        "models": str(models_path),
        "models_sha256": file_sha256(models_path),
        "evaluation_metadata": str(evaluation_metadata_path),
        "evaluation_metadata_sha256": file_sha256(evaluation_metadata_path),
        "cross_fit_folds": folds,
        "cross_fit_seed": seed,
        "timeout_seconds": float(evaluation["timeout_seconds"]),
    }
    return loaded, provenance


def cheap_candidate_row(
    passes: Sequence[dict[str, object]], start: int, end: int,
    input_features: dict[str, int | float],
    state_features: Sequence[dict[str, int | float]],
    feature_names: Sequence[str],
) -> dict[str, str]:
    interval = segment_features(passes, start, end)
    row: dict[str, str] = {}
    for name in feature_names:
        if name in interval:
            value = interval[name]
        elif name.startswith("input_"):
            value = input_features.get(name[len("input_"):], 0)
        elif name.startswith("start_"):
            value = state_features[start].get(name[len("start_"):], 0)
        elif name.startswith("end_"):
            value = state_features[end].get(name[len("end_"):], 0)
        elif name.startswith("abs_delta_"):
            base = name[len("abs_delta_"):]
            value = abs(
                float(state_features[end].get(base, 0))
                - float(state_features[start].get(base, 0))
            )
        elif name.startswith("delta_"):
            base = name[len("delta_"):]
            value = (
                float(state_features[end].get(base, 0))
                - float(state_features[start].get(base, 0))
            )
        else:
            raise ValueError(f"cannot construct deployable feature {name!r}")
        row[name] = str(value)
    return row


def shortest_path(
    node_count: int, edge_weight: dict[tuple[int, int], float],
    max_segments: int,
) -> tuple[tuple[int, int], ...]:
    """Minimum-weight path from 0 to node_count-1 with a segment cap."""
    infinity = float("inf")
    scores = np.full((max_segments + 1, node_count), infinity)
    parents: list[list[tuple[int, int] | None]] = [
        [None] * node_count for _ in range(max_segments + 1)
    ]
    scores[0, 0] = 0.0
    for count in range(1, max_segments + 1):
        for end in range(1, node_count):
            best = infinity
            best_start = -1
            for start in range(end):
                previous = scores[count - 1, start]
                if not math.isfinite(previous):
                    continue
                candidate = previous + edge_weight[(start, end)]
                if candidate < best:
                    best = candidate
                    best_start = start
            if best_start >= 0:
                scores[count, end] = best
                parents[count][end] = (count - 1, best_start)
    segment_count = min(
        range(1, max_segments + 1),
        key=lambda count: (scores[count, node_count - 1], count),
    )
    if not math.isfinite(scores[segment_count, node_count - 1]):
        raise ValueError("candidate graph contains no bounded complete path")
    edges: list[tuple[int, int]] = []
    count = segment_count
    end = node_count - 1
    while end:
        parent = parents[count][end]
        if parent is None:
            raise AssertionError("missing shortest-path predecessor")
        previous_count, start = parent
        edges.append((start, end))
        count, end = previous_count, start
    return tuple(reversed(edges))


def path_totals(
    path: Sequence[tuple[int, int]], costs: dict[tuple[int, int], float],
    risks: dict[tuple[int, int], float],
) -> tuple[float, float]:
    return (
        sum(costs[edge] for edge in path),
        sum(risks[edge] for edge in path),
    )


def path_from_cuts(cuts: Iterable[int], final_index: int) -> tuple[tuple[int, int], ...]:
    boundaries = sorted({0, final_index, *(cut for cut in cuts if 0 < cut < final_index)})
    return tuple(zip(boundaries, boundaries[1:]))


def select_path_connected_cohort(
    relative_ir: str,
    pass_count: int,
    predictions: dict[tuple[int, int], dict[str, float]],
    excluded: set[tuple[int, int]],
    max_new_segments: int,
    max_path_segments: int,
    seed: int,
    reference_paths: Sequence[tuple[tuple[int, int], ...]] | None = None,
) -> tuple[
    list[tuple[int, int]],
    dict[tuple[int, int], set[str]],
    list[dict[str, object]],
]:
    """Select missing edges only, while retaining full path plans."""
    if max_new_segments < 1:
        raise ValueError("max_new_segments must be positive")
    if max_path_segments < 1:
        raise ValueError("max_path_segments must be positive")
    costs = {edge: values["cost_seconds"] for edge, values in predictions.items()}
    risks = {edge: values["risk"] for edge, values in predictions.items()}
    final_index = pass_count - 1

    baselines = list(reference_paths or [((0, final_index),)])
    bounded_baselines = [path for path in baselines if len(path) <= max_path_segments]
    if not bounded_baselines:
        bounded_baselines = [((0, final_index),)]
    reference_risk = min(
        path_totals(path, costs, risks)[1] for path in bounded_baselines
    )

    candidate_paths: list[tuple[str, str, tuple[tuple[int, int], ...]]] = []
    seen_signatures: set[tuple[tuple[int, int], ...]] = set()

    def add_plan(name: str, kind: str, path: tuple[tuple[int, int], ...]) -> None:
        if path and path not in seen_signatures:
            seen_signatures.add(path)
            candidate_paths.append((name, kind, path))

    fastest = shortest_path(pass_count, costs, max_path_segments)
    safest = shortest_path(
        pass_count,
        {edge: risks[edge] + 1e-12 * costs[edge] for edge in predictions},
        max_path_segments,
    )
    lagrangian: list[tuple[tuple[int, int], ...]] = []
    for multiplier in LAGRANGE_MULTIPLIERS:
        path = shortest_path(
            pass_count,
            {edge: costs[edge] + multiplier * risks[edge] for edge in predictions},
            max_path_segments,
        )
        if path not in lagrangian:
            lagrangian.append(path)
    feasible = [
        path for path in lagrangian
        if path_totals(path, costs, risks)[1] <= reference_risk + 1e-10
    ]
    balanced = min(
        feasible or [safest],
        key=lambda path: (*path_totals(path, costs, risks), len(path)),
    )
    add_plan("model_guided_balanced", "prospective", balanced)
    add_plan("model_guided_fastest", "pareto", fastest)
    add_plan("model_guided_safest", "pareto", safest)

    cuts = [edge[1] for edge in balanced[:-1]]
    perturbation_paths: list[tuple[str, str, tuple[tuple[int, int], ...]]] = []
    for cut in cuts:
        for delta in (-2, -1, 1, 2):
            shifted = cut + delta
            other = [value for value in cuts if value != cut]
            path = path_from_cuts([*other, shifted], final_index)
            if len(path) <= max_path_segments:
                perturbation_paths.append(
                    (
                        f"model_guided_perturb_{cut}_{delta:+d}",
                        "local_perturbation",
                        path,
                    )
                )

    bridge_paths = []
    for cut in range(1, final_index):
        path = path_from_cuts([cut], final_index)
        uncertainty = sum(
            abs(predictions[edge]["timeout_probability"] - 0.5) for edge in path
        )
        bridge_paths.append((uncertainty, stable_order_key(seed, relative_ir, cut), cut, path))
    calibration_paths = [
        (f"model_guided_bridge_{cut:04d}", "calibration_bridge", path)
        for _, _, cut, path in sorted(bridge_paths)
    ]
    # Reserve early opportunities for both local boundary sensitivity and
    # global timeout calibration before either family can consume the cap.
    for plan in (
        perturbation_paths[:2]
        + calibration_paths[:2]
        + perturbation_paths[2:]
        + calibration_paths[2:]
    ):
        add_plan(*plan)

    selected: set[tuple[int, int]] = set()
    memberships: dict[tuple[int, int], set[str]] = defaultdict(set)
    accepted: list[dict[str, object]] = []
    for name, kind, path in candidate_paths:
        missing = {edge for edge in path if edge not in excluded}
        additional = missing - selected
        if name != "model_guided_balanced" and not additional:
            continue
        if len(selected | missing) > max_new_segments:
            if name == "model_guided_balanced":
                raise ValueError(
                    "balanced path exceeds max-new-segments-per-function; "
                    "raise the cap or lower max-path-segments"
                )
            continue
        selected.update(missing)
        for edge in missing:
            memberships[edge].add(name)
        cost, risk = path_totals(path, costs, risks)
        accepted.append({
            "name": name,
            "kind": kind,
            "predicted_cost_seconds": cost,
            "predicted_risk": risk,
            "reference_risk": reference_risk,
            "edge_count": len(path),
            "new_edge_count": len(missing),
            "edges": [
                {
                    "start_index": edge[0],
                    "end_index": edge[1],
                    "segment_id": segment_id(relative_ir, *edge),
                    "previously_measured": edge in excluded,
                    "selected_in_batch": edge in missing,
                    **predictions[edge],
                }
                for edge in path
            ],
        })
        if len(selected) == max_new_segments:
            break
    if not selected:
        raise ValueError("model-guided selection produced no unmeasured segments")
    return sorted(selected), memberships, accepted


def select_model_guided_paths(
    relative_ir: str,
    passes: Sequence[dict[str, object]],
    predictions: dict[tuple[int, int], dict[str, float]],
    excluded: set[tuple[int, int]],
    max_new_segments: int,
    max_path_segments: int,
    seed: int,
) -> tuple[list[tuple[int, int]], dict[tuple[int, int], set[str]], list[dict[str, object]]]:
    """Select with the safest existing DESTIVA/E2E path as risk reference."""
    pass_count = len(passes)
    final_index = pass_count - 1
    reference_paths = [((0, final_index),)] + [
        tuple(heuristic_segments(passes, heuristic))
        for heuristic in DESTIVA_CUTPOINT_HEURISTICS
    ]
    selected, memberships, plans = select_path_connected_cohort(
        relative_ir, pass_count, predictions, excluded,
        max_new_segments, max_path_segments, seed,
        reference_paths=reference_paths,
    )
    return selected, memberships, plans


def predictions_for_all_pairs(
    model: SegmentModel,
    passes: Sequence[dict[str, object]],
    input_features: dict[str, int | float],
    state_features: Sequence[dict[str, int | float]],
    batch_size: int = DEFAULT_PREDICTION_BATCH_SIZE,
) -> tuple[list[tuple[int, int]], dict[tuple[int, int], dict[str, float]]]:
    """Predict every interval without materializing a full survival matrix."""
    if batch_size < 1:
        raise ValueError("prediction batch size must be positive")
    pairs = [
        (start, end)
        for start in range(len(passes) - 1)
        for end in range(start + 1, len(passes))
    ]
    fields = (
        "rmst_seconds", "timeout_probability", "bad_probability",
        "success_probability", "cost_seconds", "risk",
    )
    predictions: dict[tuple[int, int], dict[str, float]] = {}
    for offset in range(0, len(pairs), batch_size):
        batch_pairs = pairs[offset:offset + batch_size]
        rows = [
            cheap_candidate_row(
                passes, start, end, input_features, state_features,
                model.transformer.names,
            )
            for start, end in batch_pairs
        ]
        predicted = model.predict(rows, np.arange(len(rows), dtype=int))
        for position, pair in enumerate(batch_pairs):
            predictions[pair] = {
                field: float(predicted[field][position]) for field in fields
            }
    return pairs, predictions


def main() -> None:
    sys.path.insert(0, str(ROOT / "mp" / "phase1"))
    from phase1_extract import find_function, ir_features_text, logical_instructions

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--functions", type=Path,
        default=ROOT / "benchmarks" / "funcs" / "acyclic.txt",
    )
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--snapshots-dir", type=Path, required=True)
    parser.add_argument(
        "--opt", type=Path,
        default=ROOT / "llvm-project" / "build" / "bin" / "opt",
    )
    parser.add_argument(
        "--models", type=Path,
        default=ROOT / "mp" / "phase3" / "phase3_output"
        / "cutpoint_evaluation" / "models.json",
    )
    parser.add_argument(
        "--model-evaluation-metadata", type=Path,
        default=ROOT / "mp" / "phase3" / "phase3_output"
        / "cutpoint_evaluation" / "evaluation.metadata.json",
    )
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument(
        "--exclude-manifest", type=Path, action="append", required=True,
        help="complete schema-v3 manifest to exclude; repeat for every prior batch",
    )
    parser.add_argument(
        "--max-new-segments-per-function", type=int, default=DEFAULT_MAX_NEW,
    )
    parser.add_argument(
        "--max-path-segments", type=int, default=DEFAULT_MAX_PATH_SEGMENTS,
    )
    parser.add_argument(
        "--prediction-batch-size", type=int,
        default=DEFAULT_PREDICTION_BATCH_SIZE,
        help="candidate intervals predicted per batch (bounds survival-matrix memory)",
    )
    parser.add_argument("--limit-functions", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.resume and args.overwrite:
        raise SystemExit("--resume and --overwrite are mutually exclusive")
    for name in (
        "root", "functions", "profiles", "manifest", "snapshots_dir", "opt",
        "models", "model_evaluation_metadata",
    ):
        setattr(args, name, getattr(args, name).resolve())
    args.exclude_manifest = [path.resolve() for path in args.exclude_manifest]
    if not args.opt.is_file():
        raise SystemExit(f"LLVM opt not found: {args.opt}")
    if (
        args.max_new_segments_per_function < 1
        or args.max_path_segments < 1
        or args.prediction_batch_size < 1
    ):
        raise SystemExit("segment, path, and prediction-batch values must be positive")

    try:
        excluded_segments, excluded_trace_identities = load_excluded_segments(
            args.exclude_manifest,
        )
    except (ValueError, json.JSONDecodeError) as error:
        raise SystemExit(str(error)) from error
    functions_file = set(load_function_paths(args.functions))
    model_functions = sorted(excluded_trace_identities)
    absent = sorted(set(model_functions) - functions_file)
    if absent:
        raise SystemExit(f"exclusion cohort contains functions absent from function list: {absent}")
    try:
        model_by_function, model_provenance = load_model_records(
            args.models, args.model_evaluation_metadata, args.model_name,
            model_functions,
        )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise SystemExit(f"cannot load selection model: {error}") from error
    paths = model_functions[:args.limit_functions] if args.limit_functions > 0 else model_functions

    args.profiles.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.snapshots_dir.mkdir(parents=True, exist_ok=True)
    existing_profiles = read_jsonl(args.profiles)
    existing_manifest = read_jsonl(args.manifest)
    if args.overwrite:
        existing_profiles = []
        existing_manifest = []
        args.profiles.write_text("")
        args.manifest.write_text("")
    elif (existing_profiles or existing_manifest) and not args.resume:
        raise SystemExit("outputs already contain records; use --resume or choose new filenames")
    elif not args.profiles.exists():
        args.profiles.write_text("")
    if not args.manifest.exists():
        args.manifest.write_text("")

    profile_by_ir: dict[str, dict[str, object]] = {}
    for row in existing_profiles:
        relative_ir = str(row.get("relative_ir", ""))
        if (
            not relative_ir or relative_ir in profile_by_ir
            or row.get("schema_version") != SCHEMA_VERSION
            or row.get("selection_policy") != SELECTION_POLICY
        ):
            raise SystemExit(f"invalid or duplicate Phase 3 profile: {relative_ir!r}")
        profile_by_ir[relative_ir] = row
    manifest_by_ir: dict[str, list[dict[str, object]]] = defaultdict(list)
    seen_segments: set[str] = set()
    for row in existing_manifest:
        identity = str(row.get("segment_id", ""))
        if not identity or identity in seen_segments or row.get("schema_version") != SCHEMA_VERSION:
            raise SystemExit(f"invalid or duplicate Phase 3 segment: {identity!r}")
        seen_segments.add(identity)
        manifest_by_ir[str(row["relative_ir"])].append(row)
    if set(manifest_by_ir) - set(profile_by_ir):
        raise SystemExit("resume manifest contains functions absent from profiles")
    for relative_ir, profile in profile_by_ir.items():
        count = len(manifest_by_ir.get(relative_ir, []))
        if count != int(profile.get("selected_segment_count", -1)):
            raise SystemExit(f"resume profile/manifest count mismatch for {relative_ir}")
        manifest_by_ir.setdefault(relative_ir, [])

    errors: list[dict[str, object]] = []
    for number, relative_ir in enumerate(paths, 1):
        if relative_ir in profile_by_ir:
            print(f"[{number}/{len(paths)}] {relative_ir}: already collected", flush=True)
            continue
        ir_path = args.root / "benchmarks" / "funcs" / relative_ir
        if not ir_path.is_file():
            errors.append({"relative_ir": relative_ir, "error": "IR file not found"})
            continue
        try:
            function = discover_function_name(
                ir_path.read_text(errors="replace"), ir_path.stem,
            )
        except ValueError as error:
            errors.append({"relative_ir": relative_ir, "error": str(error)})
            continue
        command = [
            str(args.opt), "-passes=default<O3>", "--print-before-all",
            "--print-after-all", "--print-module-scope", "-disable-output", str(ir_path),
        ]
        print(f"[{number}/{len(paths)}] tracing and scoring {relative_ir}", flush=True)
        run = subprocess.run(command, capture_output=True, text=True)
        pairs = pair_sections(parse_sections(run.stderr))
        if run.returncode != 0 or not pairs:
            errors.append({
                "relative_ir": relative_ir,
                "error": "opt failed or produced no paired leaf-pass dumps",
                "returncode": run.returncode,
                "stderr_tail": run.stderr[-4000:],
            })
            continue
        try:
            occurrences: Counter[str] = Counter()
            passes: list[dict[str, object]] = []
            for index, (name, before, after) in enumerate(pairs):
                changes = change_summary(
                    before, after, function, find_function, logical_instructions,
                )
                occurrence = occurrences[name]
                occurrences[name] += 1
                passes.append({
                    "index": index,
                    "name": name,
                    "occurrence": occurrence,
                    "diff": changes["diff"],
                    "removed": changes["removed_count"],
                    "added": changes["added_count"],
                    "modified": changes["modified_count"],
                    "n_input": changes["before_instruction_count"],
                    "change_features": changes["features"],
                })
            pass_sequence_digest = text_sha256(
                "\0".join(str(row["name"]) for row in passes)
            )
            current_trace_identity = profile_trace_identity({
                "function": function,
                "pipeline": "default<O3>",
                "pass_count": len(passes),
                "pass_sequence_sha256": pass_sequence_digest,
                "passes": passes,
            })
            if excluded_trace_identities[relative_ir] != current_trace_identity:
                raise ValueError(
                    "live pass trace differs from exclusion manifests; "
                    "segment indices cannot be safely reused"
                )

            input_features = ir_features_text(pairs[0][1], function)
            state_features = [
                ir_features_text(after, function) for _, _, after in pairs
            ]
            fold, model, record_digest = model_by_function[relative_ir]
            all_pairs, predictions = predictions_for_all_pairs(
                model, passes, input_features, state_features,
                args.prediction_batch_size,
            )
            local_excluded = {
                (start, end)
                for excluded_ir, start, end in excluded_segments
                if excluded_ir == relative_ir
            }
            chosen, memberships, path_plans = select_model_guided_paths(
                relative_ir, passes, predictions, local_excluded,
                args.max_new_segments_per_function, args.max_path_segments,
                args.seed,
            )
            if any(pair in local_excluded for pair in chosen):
                raise AssertionError("model-guided selection retained a measured edge")

            endpoint_indices = sorted({index for pair in chosen for index in pair})
            snapshot_data: dict[int, tuple[str, str]] = {}
            base = args.snapshots_dir / Path(relative_ir).with_suffix("")
            for index in endpoint_indices:
                snapshot_path = base / f"after-{index:04d}.ll"
                _, digest = write_snapshot(snapshot_path, pairs[index][2])
                snapshot_data[index] = (stored_path(snapshot_path, args.root), digest)

            profile = {
                "schema_version": SCHEMA_VERSION,
                "profile_method": PROFILE_METHOD,
                "relative_ir": relative_ir,
                "benchmark": Path(relative_ir).parts[0],
                "function": function,
                "pipeline": "default<O3>",
                "pass_count": len(passes),
                "input_features": input_features,
                "pass_sequence_sha256": pass_sequence_digest,
                "selection_policy": SELECTION_POLICY,
                "selection_model": args.model_name,
                "selection_model_record_sha256": record_digest,
                "selection_cross_fit_fold": fold,
                "all_pair_candidate_count": len(all_pairs),
                "previously_measured_candidate_count": len(local_excluded),
                "selected_segment_count": len(chosen),
                "model_guided_paths": path_plans,
                "passes": passes,
            }
            profile_digest = text_sha256(json.dumps(profile, sort_keys=True) + "\n")
            segments: list[dict[str, object]] = []
            for start, end in chosen:
                start_path, start_hash = snapshot_data[start]
                end_path, end_hash = snapshot_data[end]
                net = change_summary(
                    pairs[start][2], pairs[end][2], function,
                    find_function, logical_instructions,
                )
                features = segment_features(passes, start, end)
                features.update(cumulative_change_features(passes, start, end))
                features.update({f"net_{key}": value for key, value in net["features"].items()})
                features.update({
                    "net_removed_count": net["removed_count"],
                    "net_added_count": net["added_count"],
                    "net_modified_count": net["modified_count"],
                    "net_diff": net["diff"],
                })
                prediction = predictions[(start, end)]
                segment = {
                    "schema_version": SCHEMA_VERSION,
                    "profile_method": PROFILE_METHOD,
                    "snapshot_method": SNAPSHOT_METHOD,
                    "profile_record_sha256": profile_digest,
                    "segment_id": segment_id(relative_ir, start, end),
                    "benchmark": Path(relative_ir).parts[0],
                    "function": function,
                    "relative_ir": relative_ir,
                    "pass_count": len(passes),
                    "start_index": start,
                    "end_index": end,
                    "index_pair": f"{start}:{end}",
                    "start_pass": passes[start]["name"],
                    "start_occurrence": passes[start]["occurrence"],
                    "end_pass": passes[end]["name"],
                    "end_occurrence": passes[end]["occurrence"],
                    "selected_by": sorted(memberships[(start, end)]),
                    "selection_policy": SELECTION_POLICY,
                    "selection_model": args.model_name,
                    "selection_model_record_sha256": record_digest,
                    "model_guided_prediction": prediction,
                    "start_snapshot": start_path,
                    "end_snapshot": end_path,
                    "start_snapshot_sha256": start_hash,
                    "end_snapshot_sha256": end_hash,
                    "input_features": input_features,
                    "features": features,
                    "boundary_features": flatten_boundary_features(
                        state_features[start], state_features[end],
                    ),
                }
                segments.append(segment)
        except Exception as error:
            errors.append({"relative_ir": relative_ir, "error": str(error)})
            continue

        append_jsonl(args.profiles, profile)
        for segment in segments:
            append_jsonl(args.manifest, segment)
        profile_by_ir[relative_ir] = profile
        manifest_by_ir[relative_ir] = segments
        print(
            f"[{number}/{len(paths)}] {relative_ir}: {len(passes)} passes, "
            f"{len(all_pairs)} candidates, {len(segments)} new segments, "
            f"{len(path_plans)} complete path plans",
            flush=True,
        )

    missing = sorted(set(paths) - set(profile_by_ir))
    extra = sorted(set(profile_by_ir) - set(paths))
    complete = not errors and not missing and not extra
    llvm_commit = (
        tool_output(["git", "rev-parse", "HEAD"], cwd=args.root / "llvm-project")
        if (args.root / "llvm-project" / ".git").exists() else "unknown"
    )
    common_metadata = {
        "schema_version": SCHEMA_VERSION,
        "complete": complete,
        "profile_method": PROFILE_METHOD,
        "snapshot_method": SNAPSHOT_METHOD,
        "selection_policy": SELECTION_POLICY,
        "functions": str(args.functions),
        "requested_functions": len(paths),
        "completed_functions": len(set(paths) & set(profile_by_ir)),
        "model_cohort_functions": len(model_functions),
        "exclude_manifests": [str(path) for path in args.exclude_manifest],
        "exclude_manifest_sha256": [file_sha256(path) for path in args.exclude_manifest],
        "excluded_segment_count": len(excluded_segments),
        "max_new_segments_per_function": args.max_new_segments_per_function,
        "max_path_segments": args.max_path_segments,
        "prediction_batch_size": args.prediction_batch_size,
        "seed": args.seed,
        **model_provenance,
        "opt": str(args.opt),
        "opt_sha256": file_sha256(args.opt),
        "opt_version": tool_output([str(args.opt), "--version"]),
        "llvm_git_commit": llvm_commit,
        "destiva_git_commit": tool_output(["git", "rev-parse", "HEAD"], cwd=args.root),
        "tracking_overlay_sha256": file_sha256(
            args.root / "mp" / "phase2" / "quiet-tracking-output.patch"
        ),
        "pipeline": "default<O3>",
        "missing_functions": missing,
        "unexpected_functions": extra,
        "errors": errors,
    }
    profiles_metadata = {
        **common_metadata,
        "record_count": len(profile_by_ir),
        "profiles_sha256": file_sha256(args.profiles),
    }
    manifest_metadata = {
        **common_metadata,
        "profiles": str(args.profiles),
        "profiles_sha256": file_sha256(args.profiles),
        "segment_count": sum(len(values) for values in manifest_by_ir.values()),
        "path_plan_count": sum(
            len(profile.get("model_guided_paths", []))
            for profile in profile_by_ir.values()
        ),
        "manifest_sha256": file_sha256(args.manifest),
        "snapshots_dir": str(args.snapshots_dir),
    }
    args.profiles.with_suffix(".metadata.json").write_text(
        json.dumps(profiles_metadata, indent=2, sort_keys=True) + "\n"
    )
    args.manifest.with_suffix(".metadata.json").write_text(
        json.dumps(manifest_metadata, indent=2, sort_keys=True) + "\n"
    )
    print(f"profiles: {args.profiles}")
    print(f"manifest: {args.manifest}")
    if not complete:
        raise SystemExit(
            "model-guided collection is incomplete; inspect metadata and resume after fixing errors"
        )


if __name__ == "__main__":
    main()
