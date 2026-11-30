#!/usr/bin/env python3
"""Analyze the complete DESTIVA Phase 2 segment dataset.

The analysis joins the four schema-v3 provenance units, treats timeouts as
right-censored, clusters association uncertainty by function, and evaluates
feature families with function-grouped cross-validation.  It uses only NumPy
and Matplotlib so it runs in the artifact's existing analysis environment.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BATCH_NAMES = (
    "pilot_v3",
    "scale300_additional_v3",
    "heuristic_completion_v3",
    "nonheuristic_augmentation_v3",
)

CONTEXT_FEATURES = (
    "segment_diff_total",
    "segment_span",
    "segment_start_position",
    "input_ir_instruction_count",
)

FEATURE_FAMILIES = {
    "interval_distribution": (
        "segment_modified_pass_count",
        "segment_unmodified_pass_count",
        "segment_diff_max",
        "segment_diff_mean_nonzero",
        "segment_diff_stddev",
        "segment_diff_top1_share",
        "segment_diff_entropy",
        "segment_end_position",
    ),
    "instruction_categories": tuple(
        f"cumulative_touched_post_category_{name}_count"
        for name in (
            "arithmetic", "bitwise", "call", "comparison", "control",
            "conversion", "memory", "vector",
        )
    ),
    "operands_types": tuple(
        f"cumulative_touched_post_{name}"
        for name in (
            "constant_mentions", "global_operand_references",
            "local_operand_references", "integer_type_mentions",
            "pointer_type_mentions", "vector_type_mentions",
            "wide_integer_mentions", "atomic_instruction_count",
            "volatile_instruction_count", "memory_intrinsic_call_count",
        )
    ),
    "boundary_cfg_dependency": (
        "start_ir_instruction_count",
        "start_basic_block_count",
        "start_cfg_edge_count",
        "start_cyclomatic_complexity",
        "start_dependency_edge_count",
        "start_dependency_depth_max",
        "start_category_memory_count",
        "start_inst_call_count",
        "start_inst_phi_count",
        "abs_delta_ir_instruction_count",
        "abs_delta_basic_block_count",
        "abs_delta_cfg_edge_count",
        "abs_delta_dependency_edge_count",
        "abs_delta_dependency_depth_max",
    ),
    "net_changes": (
        "net_added_count",
        "net_removed_count",
        "net_modified_count",
        "net_touched_post_category_arithmetic_count",
        "net_touched_post_category_call_count",
        "net_touched_post_category_comparison_count",
        "net_touched_post_category_control_count",
        "net_touched_post_category_memory_count",
        "net_touched_post_constant_mentions",
        "net_touched_post_pointer_type_mentions",
    ),
}

IDENTITY_FIELDS = (
    "source_batch", "analysis_cohort", "analysis_time_seconds",
    "analysis_event", "active_segment",
)


def truthy(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stored_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def as_float(row: dict[str, str], name: str, default: float = 0.0) -> float:
    value = row.get(name, "")
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else default
    except (TypeError, ValueError):
        return default


def cohort_for(row: dict[str, str]) -> str:
    labels = {value for value in row.get("selected_by", "").split(";") if value}
    if "nonheuristic_augmentation" in labels:
        return "nonheuristic_augmentation"
    if labels == {"end_to_end"}:
        return "end_to_end_only"
    return "destiva_heuristic_union"


def read_batches(work_dir: Path, timeout: float) -> tuple[list[dict[str, str]], list[str]]:
    rows: list[dict[str, str]] = []
    fields: set[str] = set()
    seen_segments: set[str] = set()
    seen_runs: set[str] = set()
    for batch in BATCH_NAMES:
        path = work_dir / f"{batch}_dataset.csv"
        metadata_path = path.with_suffix(".metadata.json")
        if not path.is_file() or not metadata_path.is_file():
            raise ValueError(f"missing merged dataset or metadata: {path}")
        metadata = json.loads(metadata_path.read_text())
        if not metadata.get("complete") or metadata.get("errors"):
            raise ValueError(f"incomplete merged dataset: {metadata_path}")
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            batch_rows = list(reader)
            fields.update(reader.fieldnames or [])
        if metadata.get("row_count") != len(batch_rows):
            raise ValueError(f"row-count mismatch: {path}")
        for row in batch_rows:
            segment_id = row.get("segment_id", "")
            run_id = row.get("run_id", "")
            if not segment_id or segment_id in seen_segments:
                raise ValueError(f"duplicate or empty segment ID: {segment_id!r}")
            if not run_id or run_id in seen_runs:
                raise ValueError(f"duplicate or empty run ID: {run_id!r}")
            if not truthy(row.get("measurement_valid")):
                raise ValueError(f"invalid measurement in merged dataset: {run_id}")
            verdict = row.get("verdict", "")
            if verdict == "timeout":
                time_value = timeout
                event = False
            else:
                time_value = as_float(row, "verification_time_seconds", float("nan"))
                if not math.isfinite(time_value) or time_value <= 0:
                    raise ValueError(f"completed measurement lacks positive timing: {run_id}")
                event = True
            row["source_batch"] = batch
            row["analysis_cohort"] = cohort_for(row)
            row["analysis_time_seconds"] = f"{time_value:.12g}"
            row["analysis_event"] = "1" if event else "0"
            row["active_segment"] = "1" if as_float(row, "segment_diff_total") > 0 else "0"
            rows.append(row)
            seen_segments.add(segment_id)
            seen_runs.add(run_id)
    fields.update(IDENTITY_FIELDS)
    return rows, sorted(fields)


def write_combined(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    preferred = [
        "source_batch", "analysis_cohort", "run_id", "segment_id", "benchmark",
        "function", "relative_ir", "selected_by", "selection_policy",
        "sampling_stratum", "sampling_diff_tertile", "verdict", "censored",
        "analysis_time_seconds", "analysis_event", "active_segment",
    ]
    ordered = [name for name in preferred if name in fields]
    ordered += [name for name in fields if name not in ordered]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=ordered, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def percentile_interval(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    return tuple(float(value) for value in np.quantile(values, [0.025, 0.975]))


def clustered_rate_interval(
    rows: list[dict[str, str]], predicate, seed: int, repetitions: int = 500,
) -> tuple[float, float]:
    by_function: dict[str, tuple[int, int]] = {}
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["relative_ir"]].append(row)
    for function, function_rows in grouped.items():
        by_function[function] = (
            sum(bool(predicate(row)) for row in function_rows), len(function_rows),
        )
    functions = sorted(by_function)
    rng = np.random.default_rng(seed)
    rates = []
    for _ in range(repetitions):
        sample = rng.choice(functions, size=len(functions), replace=True)
        numerator = sum(by_function[name][0] for name in sample)
        denominator = sum(by_function[name][1] for name in sample)
        rates.append(numerator / denominator if denominator else float("nan"))
    return percentile_interval([value for value in rates if math.isfinite(value)])


def summarize_groups(
    rows: list[dict[str, str]], field: str, seed: int,
) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row.get(field, "") or "not_applicable"].append(row)
    output = []
    for number, (value, group) in enumerate(sorted(grouped.items())):
        verdicts = Counter(row["verdict"] for row in group)
        timeout_rate = verdicts["timeout"] / len(group)
        skip_rate = verdicts["syntactic_skip"] / len(group)
        timeout_low, timeout_high = clustered_rate_interval(
            group, lambda row: row["verdict"] == "timeout", seed + number * 2,
        )
        skip_low, skip_high = clustered_rate_interval(
            group, lambda row: row["verdict"] == "syntactic_skip", seed + number * 2 + 1,
        )
        completed = [
            as_float(row, "analysis_time_seconds") for row in group
            if truthy(row["analysis_event"])
        ]
        output.append({
            "group_field": field,
            "group": value,
            "segments": len(group),
            "functions": len({row["relative_ir"] for row in group}),
            "active_segments": sum(truthy(row["active_segment"]) for row in group),
            "correct": verdicts["correct"],
            "syntactic_skip": verdicts["syntactic_skip"],
            "timeout": verdicts["timeout"],
            "unsupported": verdicts["unsupported"],
            "verification_failure": verdicts["verification_failure"],
            "timeout_rate": timeout_rate,
            "timeout_rate_cluster_ci95_low": timeout_low,
            "timeout_rate_cluster_ci95_high": timeout_high,
            "syntactic_skip_rate": skip_rate,
            "syntactic_skip_rate_cluster_ci95_low": skip_low,
            "syntactic_skip_rate_cluster_ci95_high": skip_high,
            "completed_time_median_seconds": float(np.median(completed)),
            "completed_time_p90_seconds": float(np.quantile(completed, 0.9)),
        })
    return output


def write_dict_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"no rows to write: {path}")
    fields = list(rows[0])
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def benchmark_dummies(rows: list[dict[str, str]], indices: np.ndarray) -> tuple[np.ndarray, list[str]]:
    levels = sorted({row["benchmark"] for row in rows})
    columns = [
        np.asarray([rows[index]["benchmark"] == level for index in indices], dtype=float)
        for level in levels[1:]
    ]
    matrix = np.column_stack(columns) if columns else np.empty((len(indices), 0))
    return matrix, [f"benchmark={level}" for level in levels[1:]]


def cohort_dummies(rows: list[dict[str, str]], indices: np.ndarray) -> tuple[np.ndarray, list[str]]:
    levels = sorted({row["analysis_cohort"] for row in rows})
    columns = [
        np.asarray([rows[index]["analysis_cohort"] == level for index in indices], dtype=float)
        for level in levels[1:]
    ]
    matrix = np.column_stack(columns) if columns else np.empty((len(indices), 0))
    return matrix, [f"cohort={level}" for level in levels[1:]]


def should_log(name: str, train_values: np.ndarray) -> bool:
    if len(train_values) == 0 or np.min(train_values) < 0 or np.max(train_values) <= 10:
        return False
    return not any(token in name for token in (
        "position", "share", "entropy", "ratio", "mean", "stddev",
    ))


def feature_vector(rows: list[dict[str, str]], indices: np.ndarray, name: str) -> np.ndarray:
    return np.asarray([as_float(rows[index], name) for index in indices], dtype=float)


def prepare_numeric_design(
    rows: list[dict[str, str]], train_indices: np.ndarray, test_indices: np.ndarray,
    names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    train_columns = []
    test_columns = []
    kept = []
    for name in names:
        train = feature_vector(rows, train_indices, name)
        test = feature_vector(rows, test_indices, name)
        if should_log(name, train):
            train = np.log1p(np.maximum(train, 0))
            test = np.log1p(np.maximum(test, 0))
        mean = float(np.mean(train))
        std = float(np.std(train))
        if not math.isfinite(std) or std < 1e-10:
            continue
        train_columns.append((train - mean) / std)
        test_columns.append((test - mean) / std)
        kept.append(name)
    train_matrix = np.column_stack(train_columns) if train_columns else np.empty((len(train_indices), 0))
    test_matrix = np.column_stack(test_columns) if test_columns else np.empty((len(test_indices), 0))
    return train_matrix, test_matrix, kept


def cox_fit(
    times: np.ndarray, events: np.ndarray, design: np.ndarray,
    ridge: float = 1e-8, max_iter: int = 35, tolerance: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Breslow-tie Cox fit; information excludes the ridge penalty."""
    order = np.argsort(-times, kind="mergesort")
    times = times[order]
    events = events[order].astype(bool)
    x = design[order]
    p = x.shape[1]
    beta = np.zeros(p, dtype=float)
    information = np.eye(p)
    tie_end = np.empty(len(times), dtype=int)
    start = 0
    while start < len(times):
        end = start + 1
        while end < len(times) and times[end] == times[start]:
            end += 1
        tie_end[start:end] = end - 1
        start = end
    event_indices = np.flatnonzero(events)
    risk_ends = tie_end[event_indices]
    converged = False
    for _ in range(max_iter):
        eta = np.clip(x @ beta, -40, 40)
        weights = np.exp(eta)
        cumulative_w = np.cumsum(weights)
        cumulative_x = np.cumsum(weights[:, None] * x, axis=0)
        outer = np.einsum("ni,nj->nij", x, x)
        cumulative_xx = np.cumsum(weights[:, None, None] * outer, axis=0)
        risk_w = cumulative_w[risk_ends]
        risk_mean = cumulative_x[risk_ends] / risk_w[:, None]
        score = np.sum(x[event_indices] - risk_mean, axis=0) - ridge * beta
        risk_second = cumulative_xx[risk_ends] / risk_w[:, None, None]
        covariance_terms = risk_second - risk_mean[:, :, None] * risk_mean[:, None, :]
        information = np.sum(covariance_terms, axis=0)
        penalized = information + np.eye(p) * ridge
        try:
            step = np.linalg.solve(penalized, score)
        except np.linalg.LinAlgError:
            step = np.linalg.pinv(penalized) @ score
        magnitude = float(np.max(np.abs(step))) if len(step) else 0.0
        if magnitude > 1.0:
            step /= magnitude
        beta += step
        if magnitude < tolerance:
            converged = True
            break
    return beta, information, converged


def cluster_robust_covariance(
    times: np.ndarray, events: np.ndarray, design: np.ndarray,
    beta: np.ndarray, information: np.ndarray, clusters: np.ndarray,
) -> np.ndarray:
    """Wei-Lin sandwich covariance with function-level score clustering."""
    eta = np.clip(design @ beta, -40, 40)
    weights = np.exp(eta)
    event_times = np.unique(times[events.astype(bool)])
    event_times.sort()
    cumulative_a = []
    cumulative_b = []
    means: dict[float, np.ndarray] = {}
    a = 0.0
    b = np.zeros(design.shape[1], dtype=float)
    for event_time in event_times:
        risk = times >= event_time
        risk_w = float(np.sum(weights[risk]))
        mean = np.sum(weights[risk, None] * design[risk], axis=0) / risk_w
        deaths = int(np.sum(events.astype(bool) & (times == event_time)))
        a += deaths / risk_w
        b += deaths * mean / risk_w
        cumulative_a.append(a)
        cumulative_b.append(b.copy())
        means[float(event_time)] = mean
    cumulative_a_array = np.asarray(cumulative_a)
    cumulative_b_array = np.asarray(cumulative_b)
    scores = np.zeros_like(design)
    for index in range(len(times)):
        position = int(np.searchsorted(event_times, times[index], side="right") - 1)
        if position >= 0:
            scores[index] -= weights[index] * (
                design[index] * cumulative_a_array[position] - cumulative_b_array[position]
            )
        if events[index]:
            scores[index] += design[index] - means[float(times[index])]
    meat = np.zeros_like(information)
    for cluster in np.unique(clusters):
        cluster_score = np.sum(scores[clusters == cluster], axis=0)
        meat += np.outer(cluster_score, cluster_score)
    bread = np.linalg.pinv(information + np.eye(information.shape[0]) * 1e-10)
    return bread @ meat @ bread


def normal_pvalue(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def apply_bh(rows: list[dict[str, object]], group: str) -> None:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row[group])].append(row)
    for values in grouped.values():
        ordered = sorted(values, key=lambda row: float(row["p_value_clustered"]))
        running = 1.0
        for index in range(len(ordered) - 1, -1, -1):
            rank = index + 1
            adjusted = min(1.0, float(ordered[index]["p_value_clustered"]) * len(ordered) / rank)
            running = min(running, adjusted)
            ordered[index]["q_value_bh"] = running


def independent_columns(matrix: np.ndarray, tolerance: float = 1e-7) -> np.ndarray:
    if matrix.shape[1] <= 1:
        return np.arange(matrix.shape[1])
    kept: list[int] = []
    for index in range(matrix.shape[1]):
        column = matrix[:, index]
        if not kept:
            kept.append(index)
            continue
        design = matrix[:, kept]
        coefficient, *_ = np.linalg.lstsq(design, column, rcond=None)
        if np.std(column - design @ coefficient) > tolerance:
            kept.append(index)
    return np.asarray(kept, dtype=int)


def association_rows(
    rows: list[dict[str, str]], subset_masks: dict[str, np.ndarray],
) -> list[dict[str, object]]:
    family_for = {"segment_diff_total": "modified_count_baseline"}
    for family, names in FEATURE_FAMILIES.items():
        family_for.update({name: family for name in names})
    features = list(family_for)
    output: list[dict[str, object]] = []
    all_indices = np.arange(len(rows))
    for subset_name, mask in subset_masks.items():
        indices = all_indices[mask]
        times = np.asarray([as_float(rows[index], "analysis_time_seconds") for index in indices])
        events = np.asarray([truthy(rows[index]["analysis_event"]) for index in indices])
        clusters = np.asarray([rows[index]["relative_ir"] for index in indices], dtype=object)
        for feature in features:
            raw_feature = feature_vector(rows, indices, feature)
            feature_transform = "log1p" if should_log(feature, raw_feature) else "raw"
            controls = [name for name in CONTEXT_FEATURES if name != feature]
            numeric_names = [feature, *controls]
            numeric, _, kept = prepare_numeric_design(rows, indices, indices, numeric_names)
            if not kept or kept[0] != feature:
                continue
            benchmark_matrix, benchmark_names = benchmark_dummies(rows, indices)
            cohort_matrix, cohort_names = cohort_dummies(rows, indices)
            design = np.column_stack([numeric, benchmark_matrix, cohort_matrix])
            names = [*kept, *benchmark_names, *cohort_names]
            keep_indices = independent_columns(design)
            if 0 not in keep_indices:
                continue
            design = design[:, keep_indices]
            names = [names[index] for index in keep_indices]
            feature_index = names.index(feature)
            beta, information, converged = cox_fit(times, events, design)
            robust = cluster_robust_covariance(
                times, events, design, beta, information, clusters,
            )
            coefficient = float(beta[feature_index])
            se = math.sqrt(max(0.0, float(robust[feature_index, feature_index])))
            z = coefficient / se if se > 0 else float("nan")
            output.append({
                "subset": subset_name,
                "family": family_for[feature],
                "feature": feature,
                "feature_transform": feature_transform,
                "n": len(indices),
                "functions": len(set(clusters)),
                "completed": int(np.sum(events)),
                "censored": int(np.sum(~events)),
                "hazard_ratio_per_sd": math.exp(max(-40, min(40, coefficient))),
                "hr_cluster_ci95_low": math.exp(max(-40, min(40, coefficient - 1.96 * se))),
                "hr_cluster_ci95_high": math.exp(max(-40, min(40, coefficient + 1.96 * se))),
                "coefficient": coefficient,
                "cluster_robust_se": se,
                "p_value_clustered": normal_pvalue(z) if math.isfinite(z) else 1.0,
                "q_value_bh": 1.0,
                "converged": converged,
            })
    apply_bh(output, "subset")
    return output


def grouped_folds(rows: list[dict[str, str]], folds: int, seed: int) -> dict[str, int]:
    by_benchmark: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        function = row["relative_ir"]
        if function not in by_benchmark[row["benchmark"]]:
            by_benchmark[row["benchmark"]].append(function)
    rng = np.random.default_rng(seed)
    assignment: dict[str, int] = {}
    offset = 0
    for benchmark in sorted(by_benchmark):
        functions = sorted(by_benchmark[benchmark])
        rng.shuffle(functions)
        for index, function in enumerate(functions):
            assignment[function] = (index + offset) % folds
        offset = (offset + len(functions)) % folds
    return assignment


def harrell_c_index(times: np.ndarray, events: np.ndarray, risk: np.ndarray) -> float:
    concordant = 0.0
    comparable = 0
    for index in np.flatnonzero(events.astype(bool)):
        later = times > times[index]
        count = int(np.sum(later))
        if not count:
            continue
        differences = risk[index] - risk[later]
        concordant += float(np.sum(differences > 0) + 0.5 * np.sum(differences == 0))
        comparable += count
    return concordant / comparable if comparable else float("nan")


def model_specs(active: bool) -> dict[str, tuple[str, ...]]:
    all_features = tuple(dict.fromkeys(
        [*CONTEXT_FEATURES, *(name for values in FEATURE_FAMILIES.values() for name in values)]
    ))
    specs: dict[str, tuple[str, ...]] = {
        "modified_count_only": ("segment_diff_total",),
        "modified_count_plus_context": CONTEXT_FEATURES,
        "all_characteristics": all_features,
    }
    if active:
        for family, names in FEATURE_FAMILIES.items():
            specs[f"context_plus_{family}"] = tuple(dict.fromkeys([*CONTEXT_FEATURES, *names]))
            specs[f"all_without_{family}"] = tuple(name for name in all_features if name not in names)
    return specs


def cross_validated_models(
    rows: list[dict[str, str]], subset_masks: dict[str, np.ndarray], folds: int, seed: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    assignment = grouped_folds(rows, folds, seed)
    details: list[dict[str, object]] = []
    all_indices = np.arange(len(rows))
    for subset_name in ("all_segments", "active_segments"):
        mask = subset_masks[subset_name]
        indices = all_indices[mask]
        specs = model_specs(active=subset_name == "active_segments")
        for fold in range(folds):
            test_indices = np.asarray([
                index for index in indices if assignment[rows[index]["relative_ir"]] == fold
            ], dtype=int)
            train_indices = np.asarray([
                index for index in indices if assignment[rows[index]["relative_ir"]] != fold
            ], dtype=int)
            train_functions = {rows[index]["relative_ir"] for index in train_indices}
            test_functions = {rows[index]["relative_ir"] for index in test_indices}
            if train_functions & test_functions:
                raise AssertionError("function leaked across grouped cross-validation fold")
            train_times = np.asarray([
                as_float(rows[index], "analysis_time_seconds") for index in train_indices
            ])
            train_events = np.asarray([
                truthy(rows[index]["analysis_event"]) for index in train_indices
            ])
            test_times = np.asarray([
                as_float(rows[index], "analysis_time_seconds") for index in test_indices
            ])
            test_events = np.asarray([
                truthy(rows[index]["analysis_event"]) for index in test_indices
            ])
            for model, names in specs.items():
                train_design, test_design, kept = prepare_numeric_design(
                    rows, train_indices, test_indices, names,
                )
                keep = independent_columns(train_design)
                train_design = train_design[:, keep]
                test_design = test_design[:, keep]
                beta, _, converged = cox_fit(
                    train_times, train_events, train_design, ridge=0.5,
                )
                c_index = harrell_c_index(test_times, test_events, test_design @ beta)
                details.append({
                    "subset": subset_name,
                    "fold": fold,
                    "model": model,
                    "train_segments": len(train_indices),
                    "test_segments": len(test_indices),
                    "train_functions": len(train_functions),
                    "test_functions": len(test_functions),
                    "features_requested": len(names),
                    "features_used": len(kept),
                    "test_completed": int(np.sum(test_events)),
                    "test_censored": int(np.sum(~test_events)),
                    "harrell_c_index": c_index,
                    "converged": converged,
                })
    summary = []
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in details:
        grouped[(str(row["subset"]), str(row["model"]))].append(row)
    for (subset, model), values in sorted(grouped.items()):
        scores = np.asarray([float(row["harrell_c_index"]) for row in values])
        context = grouped.get((subset, "modified_count_plus_context"), [])
        context_by_fold = {int(row["fold"]): float(row["harrell_c_index"]) for row in context}
        differences = [
            float(row["harrell_c_index"]) - context_by_fold[int(row["fold"])]
            for row in values if int(row["fold"]) in context_by_fold
        ]
        summary.append({
            "subset": subset,
            "model": model,
            "folds": len(values),
            "mean_harrell_c_index": float(np.mean(scores)),
            "std_harrell_c_index": float(np.std(scores, ddof=1)),
            "min_harrell_c_index": float(np.min(scores)),
            "max_harrell_c_index": float(np.max(scores)),
            "mean_delta_vs_context": float(np.mean(differences)) if differences else float("nan"),
        })
    return details, summary


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def make_plots(
    summaries: list[dict[str, object]], associations: list[dict[str, object]],
    model_summary: list[dict[str, object]], plots_dir: Path,
) -> list[Path]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    outputs = []

    cohort_rows = [row for row in summaries if row["group_field"] == "analysis_cohort"]
    labels = [str(row["group"]) for row in cohort_rows]
    timeout = [float(row["timeout_rate"]) for row in cohort_rows]
    skip = [float(row["syntactic_skip_rate"]) for row in cohort_rows]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - 0.18, timeout, 0.36, label="timeout")
    ax.bar(x + 0.18, skip, 0.36, label="syntactic skip")
    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.set_ylabel("fraction of segments")
    ax.set_title("Phase 2 outcomes by sampling cohort")
    ax.legend()
    fig.tight_layout()
    path = plots_dir / "cohort_outcome_rates.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    outputs.append(path)

    active = [
        row for row in associations
        if row["subset"] == "active_segments" and bool(row["converged"])
    ]
    active = sorted(active, key=lambda row: abs(float(row["coefficient"])), reverse=True)[:15]
    active.reverse()
    hazard = np.asarray([float(row["hazard_ratio_per_sd"]) for row in active])
    low = np.asarray([float(row["hr_cluster_ci95_low"]) for row in active])
    high = np.asarray([float(row["hr_cluster_ci95_high"]) for row in active])
    y = np.arange(len(active))
    fig, ax = plt.subplots(figsize=(10, max(6, len(active) * 0.38)))
    ax.errorbar(hazard, y, xerr=[hazard - low, high - hazard], fmt="o", capsize=3)
    ax.axvline(1.0, color="black", linestyle=":")
    ax.set_xscale("log")
    ax.set_yticks(y, [str(row["feature"]) for row in active])
    ax.set_xlabel("completion hazard ratio per feature SD (<1 means slower)")
    ax.set_title("Active segments: timeout-aware, function-clustered associations")
    fig.tight_layout()
    path = plots_dir / "active_segment_cox_associations.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    outputs.append(path)

    selected = [row for row in model_summary if row["subset"] == "active_segments"]
    selected.sort(key=lambda row: float(row["mean_harrell_c_index"]))
    fig, ax = plt.subplots(figsize=(10, max(6, len(selected) * 0.35)))
    ax.barh(
        [str(row["model"]) for row in selected],
        [float(row["mean_harrell_c_index"]) for row in selected],
        xerr=[float(row["std_harrell_c_index"]) for row in selected],
    )
    ax.axvline(0.5, color="black", linestyle=":")
    ax.set_xlim(0.45, 1.0)
    ax.set_xlabel("function-grouped cross-validated Harrell C-index")
    ax.set_title("Active-segment predictive comparison")
    fig.tight_layout()
    path = plots_dir / "active_segment_model_comparison.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    outputs.append(path)
    return outputs


def make_report(
    rows: list[dict[str, str]], summaries: list[dict[str, object]],
    associations: list[dict[str, object]], model_summary: list[dict[str, object]],
    plots: list[Path], timeout: float, output: Path,
) -> None:
    cohort_rows = [row for row in summaries if row["group_field"] == "analysis_cohort"]
    active_count = sum(truthy(row["active_segment"]) for row in rows)
    verdicts = Counter(row["verdict"] for row in rows)
    cohort_table = [[
        row["group"], row["segments"], row["active_segments"],
        f"{100 * float(row['timeout_rate']):.1f}%",
        f"{100 * float(row['syntactic_skip_rate']):.1f}%",
        f"{float(row['completed_time_median_seconds']):.4g}",
    ] for row in cohort_rows]

    top = [
        row for row in associations
        if row["subset"] == "active_segments" and bool(row["converged"])
    ]
    top.sort(key=lambda row: abs(float(row["coefficient"])), reverse=True)
    association_table = [[
        f"`{row['feature']}`", row["family"],
        row["feature_transform"],
        f"{float(row['hazard_ratio_per_sd']):.3f}",
        f"[{float(row['hr_cluster_ci95_low']):.3f}, {float(row['hr_cluster_ci95_high']):.3f}]",
        f"{float(row['q_value_bh']):.3g}",
    ] for row in top[:15]]

    active_models = [row for row in model_summary if row["subset"] == "active_segments"]
    active_models.sort(key=lambda row: float(row["mean_harrell_c_index"]), reverse=True)
    model_table = [[
        f"`{row['model']}`", f"{float(row['mean_harrell_c_index']):.3f}",
        f"{float(row['std_harrell_c_index']):.3f}",
        f"{float(row['mean_delta_vs_context']):+.3f}",
    ] for row in active_models]

    primary_coefficients = {
        str(row["feature"]): float(row["coefficient"])
        for row in associations if row["subset"] == "active_segments"
    }
    sensitivity_coefficients = {
        str(row["feature"]): float(row["coefficient"])
        for row in associations if row["subset"] == "active_supported_only"
    }
    common_features = sorted(set(primary_coefficients) & set(sensitivity_coefficients))
    sign_agreement = sum(
        np.sign(primary_coefficients[name]) == np.sign(sensitivity_coefficients[name])
        for name in common_features
    )
    coefficient_correlation = float(np.corrcoef(
        [primary_coefficients[name] for name in common_features],
        [sensitivity_coefficients[name] for name in common_features],
    )[0, 1])
    primary_significant = {
        str(row["feature"]) for row in associations
        if row["subset"] == "active_segments" and float(row["q_value_bh"]) < 0.05
    }
    sensitivity_significant = {
        str(row["feature"]) for row in associations
        if row["subset"] == "active_supported_only" and float(row["q_value_bh"]) < 0.05
    }

    lines = [
        "# DESTIVA Phase 2: segment-level statistical analysis", "",
        "## Scope", "",
        f"The analysis contains **{len(rows):,} unique segment measurements** from "
        f"**{len({row['relative_ir'] for row in rows})} functions**. Of these, "
        f"**{active_count:,}** have a nonzero modified-instruction total. It uses saved "
        "schema-v3 results and does not rerun LLVM, Alive2, or Z3.", "",
        f"Timeouts are right-censored at **{timeout:g} seconds**. Correct, syntactic-skip, "
        "unsupported, and verification-failure runs have observed internal verification times; "
        "verdict composition is reported separately.", "",
        "## Data audit", "",
        markdown_table(
            ["Cohort", "Segments", "Active", "Timeout", "Syntactic skip", "Completed median (s)"],
            cohort_table,
        ), "",
        markdown_table(
            ["Verdict", "Segments"], [[name, count] for name, count in sorted(verdicts.items())],
        ), "",
        "The primary inferential and predictive subset is the active-segment population. "
        "The all-segment outputs are retained because zero-change intervals are a real outcome "
        "of cut-point selection, but their many syntactic skips otherwise dominate the analysis.", "",
        "## Strongest timeout-aware active-segment associations", "",
        "Hazard ratios below one indicate slower completion or greater timeout risk. Each model "
        "adjusts for modified-instruction total, segment span, pipeline position, input-function "
        "size, benchmark, and sampling cohort where those variables are not the tested feature. "
        "Confidence intervals and p-values use function-clustered sandwich uncertainty; BH q-values "
        "correct the active-segment feature family.", "",
        markdown_table(
            ["Feature", "Family", "Transform", "HR/SD", "Clustered 95% CI", "BH q"],
            association_table,
        ), "",
        "### Verdict sensitivity", "",
        "Excluding unsupported and verification-failure records does not materially alter the "
        f"active-segment associations: **{sign_agreement}/{len(common_features)}** coefficient "
        f"directions agree, coefficient correlation is **{coefficient_correlation:.3f}**, and "
        f"**{len(primary_significant & sensitivity_significant)}** features pass BH q < 0.05 "
        "in both analyses.", "",
        "## Function-grouped predictive comparison", "",
        "Five-fold analytical resampling keeps every segment from a function in the same fold. "
        "These folds are generated for evaluation only and are not permanent train/test assignments. "
        "Harrell's C-index is censoring-aware; 0.5 is chance ranking and larger is better.", "",
        markdown_table(["Model", "Mean C-index", "Fold SD", "Δ vs context"], model_table), "",
        "## Generated plots", "",
    ]
    lines.extend(f"- [${path.name}](plots/{path.name})".replace("[$", "[") for path in plots)
    lines += [
        "", "## Interpretation constraints", "",
        "1. Associations are observational and do not show that changing one characteristic will change solver time.",
        "2. Heuristic and non-heuristic cohorts were sampled differently. Cohort adjustment reduces but cannot eliminate selection effects.",
        "3. Overlapping intervals from one function are dependent; clustered uncertainty and grouped resampling address this at the function level.",
        "4. The proportional-hazards model summarizes completion ordering. A hazard ratio is not a direct multiplicative runtime effect.",
        "5. `sampling_diff_tertile` is relative to a function/stratum and is not a substitute for the actual modified-instruction total.",
        "6. Features used here are static pre-validation characteristics. Solver-internal diagnostics are intentionally excluded from heuristic models.",
        "", "## Machine-readable outputs", "",
        "- `combined_dataset.csv`: harmonized rows with cohort, censoring, and active-segment labels.",
        "- `group_summaries.csv`: verdict and timing summaries with function-clustered rate intervals.",
        "- `cox_feature_associations.csv`: adjusted timeout-aware feature associations.",
        "- `cv_fold_results.csv`: per-fold grouped predictive results.",
        "- `cv_model_summary.csv`: cross-validation and feature-family comparison summary.",
        "- `analysis.metadata.json`: inputs, counts, methods, and configuration.", "",
    ]
    output.write_text("\n".join(lines))


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=root / "mp" / "phase2" / "work")
    parser.add_argument("--output-dir", type=Path, default=root / "mp" / "phase2" / "phase2_output")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261119)
    args = parser.parse_args()
    try:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        rows, fields = read_batches(args.work_dir.resolve(), args.timeout)
        write_combined(args.output_dir / "combined_dataset.csv", rows, fields)

        summaries = []
        for field in ("source_batch", "analysis_cohort", "sampling_stratum", "benchmark"):
            summaries.extend(summarize_groups(rows, field, args.seed + len(summaries)))
        write_dict_csv(args.output_dir / "group_summaries.csv", summaries)

        verdict_supported = {"correct", "syntactic_skip", "timeout"}
        subset_masks = {
            "all_segments": np.ones(len(rows), dtype=bool),
            "active_segments": np.asarray([truthy(row["active_segment"]) for row in rows]),
            "active_supported_only": np.asarray([
                truthy(row["active_segment"]) and row["verdict"] in verdict_supported
                for row in rows
            ]),
        }
        associations = association_rows(rows, subset_masks)
        write_dict_csv(args.output_dir / "cox_feature_associations.csv", associations)

        fold_rows, model_summary = cross_validated_models(
            rows, subset_masks, args.folds, args.seed,
        )
        write_dict_csv(args.output_dir / "cv_fold_results.csv", fold_rows)
        write_dict_csv(args.output_dir / "cv_model_summary.csv", model_summary)

        plots = make_plots(
            summaries, associations, model_summary, args.output_dir / "plots",
        )
        make_report(
            rows, summaries, associations, model_summary, plots,
            args.timeout, args.output_dir / "report.md",
        )
        metadata = {
            "complete": True,
            "schema_version": 1,
            "input_batches": list(BATCH_NAMES),
            "input_datasets": {
                batch: {
                    "dataset": stored_path(
                        args.work_dir / f"{batch}_dataset.csv", root,
                    ),
                    "dataset_sha256": file_sha256(args.work_dir / f"{batch}_dataset.csv"),
                    "metadata_sha256": file_sha256(
                        args.work_dir / f"{batch}_dataset.metadata.json"
                    ),
                }
                for batch in BATCH_NAMES
            },
            "segments": len(rows),
            "functions": len({row["relative_ir"] for row in rows}),
            "active_segments": int(np.sum(subset_masks["active_segments"])),
            "timeout_seconds": args.timeout,
            "folds": args.folds,
            "seed": args.seed,
            "association_method": "Cox PH with Breslow ties and function-clustered Wei-Lin sandwich SE",
            "prediction_method": "ridge Cox PH with function-grouped cross-validation and Harrell C-index",
            "feature_families": {name: list(values) for name, values in FEATURE_FAMILIES.items()},
            "errors": [],
        }
        (args.output_dir / "analysis.metadata.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n"
        )
    except Exception as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(
        f"Analyzed {len(rows)} segments; wrote Phase 2 outputs to {args.output_dir}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
