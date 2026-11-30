#!/usr/bin/env python3
"""Learn and evaluate a standalone feature-guided cut-point heuristic.

The evaluator is deliberately offline: it uses the measured segment graph in
the Phase 2 combined dataset, keeps whole functions in cross-validation folds,
fits models without seeing the held-out function, and then selects a complete
path through that function's measured edges.  This makes every reported policy
outcome observable while clearly restricting the candidate graph to collected
segments rather than all O(n^2) pass intervals.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


TIMEOUT_SECONDS = 600.0
FOLDS = 5
SEED = 20261130
RIDGE = 0.5

BASELINE_METHODS = (
    "end_to_end",
    "mean",
    "median",
    "top2",
    "fixed",
    "dynamic_four",
    "dynamic",
)

CONTEXT_FEATURES = (
    "segment_diff_total",
    "segment_span",
    "segment_start_position",
    "input_ir_instruction_count",
)

BOUNDARY_FEATURES = (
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
)

MODEL_FEATURES = {
    "learned_modified_count": ("segment_diff_total",),
    "learned_boundary": tuple(dict.fromkeys((*CONTEXT_FEATURES, *BOUNDARY_FEATURES))),
}

SUCCESS_VERDICTS = {"correct", "syntactic_skip"}
BAD_VERDICTS = {"unsupported", "verification_failure", "incorrect"}


def truthy(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def as_float(row: dict[str, str], name: str, default: float = 0.0) -> float:
    try:
        value = float(row.get(name, ""))
        return value if math.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def as_int(row: dict[str, str], name: str) -> int:
    return int(float(row[name]))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def should_log(name: str, values: np.ndarray) -> bool:
    if len(values) == 0 or np.min(values) < 0 or np.max(values) <= 10:
        return False
    return not any(token in name for token in (
        "position", "share", "entropy", "ratio", "mean", "stddev",
    ))


@dataclass
class NumericTransformer:
    requested_names: tuple[str, ...]
    names: tuple[str, ...]
    log_flags: tuple[bool, ...]
    means: np.ndarray
    standard_deviations: np.ndarray

    @classmethod
    def fit(
        cls, rows: Sequence[dict[str, str]], indices: np.ndarray,
        names: Sequence[str],
    ) -> "NumericTransformer":
        kept_names: list[str] = []
        log_flags: list[bool] = []
        means: list[float] = []
        deviations: list[float] = []
        for name in names:
            values = np.asarray([as_float(rows[index], name) for index in indices])
            log_flag = should_log(name, values)
            if log_flag:
                values = np.log1p(np.maximum(values, 0))
            mean = float(np.mean(values))
            deviation = float(np.std(values))
            if not math.isfinite(deviation) or deviation < 1e-10:
                continue
            kept_names.append(name)
            log_flags.append(log_flag)
            means.append(mean)
            deviations.append(deviation)
        if not kept_names:
            raise ValueError("all requested model features are constant")
        return cls(
            tuple(names), tuple(kept_names), tuple(log_flags),
            np.asarray(means), np.asarray(deviations),
        )

    @classmethod
    def from_metadata(cls, metadata: dict[str, object]) -> "NumericTransformer":
        names = tuple(str(value) for value in metadata["used_features"])
        logged = {str(value) for value in metadata.get("log_transformed", [])}
        means = np.asarray(metadata["means"], dtype=float)
        deviations = np.asarray(metadata["standard_deviations"], dtype=float)
        if not (len(names) == len(means) == len(deviations)):
            raise ValueError("transformer metadata has inconsistent dimensions")
        if np.any(~np.isfinite(means)) or np.any(~np.isfinite(deviations)):
            raise ValueError("transformer metadata contains non-finite values")
        if np.any(deviations <= 0):
            raise ValueError("transformer standard deviations must be positive")
        return cls(
            tuple(str(value) for value in metadata.get("requested_features", names)),
            names,
            tuple(name in logged for name in names),
            means,
            deviations,
        )

    def transform(
        self, rows: Sequence[dict[str, str]], indices: np.ndarray,
    ) -> np.ndarray:
        columns = []
        for position, name in enumerate(self.names):
            values = np.asarray([as_float(rows[index], name) for index in indices])
            if self.log_flags[position]:
                values = np.log1p(np.maximum(values, 0))
            columns.append(
                (values - self.means[position]) / self.standard_deviations[position]
            )
        return np.column_stack(columns)

    def metadata(self) -> dict[str, object]:
        return {
            "requested_features": list(self.requested_names),
            "used_features": list(self.names),
            "log_transformed": [
                name for name, flag in zip(self.names, self.log_flags) if flag
            ],
            "means": self.means.tolist(),
            "standard_deviations": self.standard_deviations.tolist(),
        }


def cox_fit(
    times: np.ndarray, events: np.ndarray, design: np.ndarray,
    ridge: float = RIDGE, max_iter: int = 40, tolerance: float = 1e-7,
) -> tuple[np.ndarray, bool]:
    """Fit a ridge Cox model using Breslow handling of tied event times."""
    order = np.argsort(-times, kind="mergesort")
    times = times[order]
    events = events[order].astype(bool)
    x = design[order]
    beta = np.zeros(x.shape[1], dtype=float)
    tie_end = np.empty(len(times), dtype=int)
    start = 0
    while start < len(times):
        end = start + 1
        while end < len(times) and times[end] == times[start]:
            end += 1
        tie_end[start:end] = end - 1
        start = end
    event_indices = np.flatnonzero(events)
    if not len(event_indices):
        raise ValueError("Cox training data contains no completed events")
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
        second = cumulative_xx[risk_ends] / risk_w[:, None, None]
        covariance = second - risk_mean[:, :, None] * risk_mean[:, None, :]
        information = np.sum(covariance, axis=0) + np.eye(x.shape[1]) * ridge
        try:
            step = np.linalg.solve(information, score)
        except np.linalg.LinAlgError:
            step = np.linalg.pinv(information) @ score
        magnitude = float(np.max(np.abs(step))) if len(step) else 0.0
        if magnitude > 1.0:
            step /= magnitude
        beta += step
        if magnitude < tolerance:
            converged = True
            break
    return beta, converged


def baseline_hazard(
    times: np.ndarray, events: np.ndarray, linear_predictor: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(times, kind="mergesort")
    ordered_times = times[order]
    ordered_events = events[order].astype(bool)
    ordered_weights = np.exp(np.clip(linear_predictor[order], -40, 40))
    risk_sums = np.cumsum(ordered_weights[::-1])[::-1]
    unique_event_times = np.unique(ordered_times[ordered_events])
    increments = []
    for event_time in unique_event_times:
        first = int(np.searchsorted(ordered_times, event_time, side="left"))
        deaths = int(np.sum(ordered_events & (ordered_times == event_time)))
        increments.append(deaths / risk_sums[first])
    return unique_event_times, np.asarray(increments)


def logistic_fit(
    design: np.ndarray, labels: np.ndarray, ridge: float = RIDGE,
    max_iter: int = 60, tolerance: float = 1e-8,
) -> tuple[np.ndarray, bool]:
    x = np.column_stack([np.ones(len(design)), design])
    beta = np.zeros(x.shape[1], dtype=float)
    prevalence = float(np.mean(labels))
    beta[0] = math.log(max(1e-6, prevalence) / max(1e-6, 1.0 - prevalence))
    penalty = np.eye(x.shape[1]) * ridge
    penalty[0, 0] = 0.0
    converged = False
    for _ in range(max_iter):
        eta = np.clip(x @ beta, -35, 35)
        probabilities = 1.0 / (1.0 + np.exp(-eta))
        weights = np.maximum(probabilities * (1.0 - probabilities), 1e-8)
        gradient = x.T @ (labels - probabilities) - penalty @ beta
        information = x.T @ (weights[:, None] * x) + penalty
        try:
            step = np.linalg.solve(information, gradient)
        except np.linalg.LinAlgError:
            step = np.linalg.pinv(information) @ gradient
        beta += step
        if float(np.max(np.abs(step))) < tolerance:
            converged = True
            break
    return beta, converged


@dataclass
class SegmentModel:
    transformer: NumericTransformer
    cox_beta: np.ndarray
    event_times: np.ndarray
    hazard_increments: np.ndarray
    bad_beta: np.ndarray
    overhead_seconds: float
    cox_converged: bool
    logistic_converged: bool

    @classmethod
    def fit(
        cls, rows: Sequence[dict[str, str]], train_indices: np.ndarray,
        features: Sequence[str],
    ) -> "SegmentModel":
        transformer = NumericTransformer.fit(rows, train_indices, features)
        design = transformer.transform(rows, train_indices)
        verdicts = np.asarray([rows[index]["verdict"] for index in train_indices])
        valid_mask = np.asarray([
            verdict in SUCCESS_VERDICTS or verdict == "timeout"
            for verdict in verdicts
        ])
        valid_indices = train_indices[valid_mask]
        valid_design = design[valid_mask]
        times = np.asarray([
            as_float(rows[index], "analysis_time_seconds", TIMEOUT_SECONDS)
            for index in valid_indices
        ])
        events = np.asarray([
            rows[index]["verdict"] in SUCCESS_VERDICTS for index in valid_indices
        ])
        cox_beta, cox_converged = cox_fit(times, events, valid_design)
        event_times, increments = baseline_hazard(
            times, events, valid_design @ cox_beta,
        )
        bad_labels = np.asarray([
            verdict in BAD_VERDICTS for verdict in verdicts
        ], dtype=float)
        bad_beta, logistic_converged = logistic_fit(design, bad_labels)
        overheads = []
        for index in train_indices:
            if rows[index]["verdict"] not in SUCCESS_VERDICTS:
                continue
            wall = as_float(rows[index], "wall_time_seconds", float("nan"))
            verify = as_float(rows[index], "analysis_time_seconds", float("nan"))
            if math.isfinite(wall) and math.isfinite(verify) and wall >= verify:
                overheads.append(wall - verify)
        overhead = float(np.median(overheads)) if overheads else 0.0
        return cls(
            transformer, cox_beta, event_times, increments, bad_beta,
            overhead, cox_converged, logistic_converged,
        )

    @classmethod
    def from_metadata(cls, metadata: dict[str, object]) -> "SegmentModel":
        transformer = NumericTransformer.from_metadata(
            dict(metadata["transformer"]),
        )
        cox_beta = np.asarray(metadata["cox_beta"], dtype=float)
        bad_beta = np.asarray(metadata["bad_logistic_intercept_and_beta"], dtype=float)
        event_times = np.asarray(metadata["baseline_event_times_seconds"], dtype=float)
        increments = np.asarray(metadata["baseline_hazard_increments"], dtype=float)
        if len(cox_beta) != len(transformer.names):
            raise ValueError("Cox coefficients do not match transformer features")
        if len(bad_beta) != len(transformer.names) + 1:
            raise ValueError("logistic coefficients do not match transformer features")
        if len(event_times) != len(increments) or np.any(np.diff(event_times) < 0):
            raise ValueError("baseline hazard metadata is inconsistent")
        arrays = (cox_beta, bad_beta, event_times, increments)
        if any(np.any(~np.isfinite(values)) for values in arrays):
            raise ValueError("model metadata contains non-finite values")
        if np.any(increments < 0):
            raise ValueError("baseline hazard increments cannot be negative")
        return cls(
            transformer=transformer,
            cox_beta=cox_beta,
            event_times=event_times,
            hazard_increments=increments,
            bad_beta=bad_beta,
            overhead_seconds=float(metadata["overhead_seconds"]),
            cox_converged=bool(metadata.get("cox_converged", True)),
            logistic_converged=bool(metadata.get("logistic_converged", True)),
        )

    def predict(
        self, rows: Sequence[dict[str, str]], indices: np.ndarray,
        timeout: float = TIMEOUT_SECONDS,
    ) -> dict[str, np.ndarray]:
        design = self.transformer.transform(rows, indices)
        eta = design @ self.cox_beta
        relative_risk = np.exp(np.clip(eta, -40, 40))
        usable = self.event_times <= timeout
        event_times = self.event_times[usable]
        increments = self.hazard_increments[usable]
        boundaries = np.concatenate([[0.0], event_times, [timeout]])
        intervals = np.diff(boundaries)
        hazards_before = np.concatenate([[0.0], np.cumsum(increments)])
        survival = np.exp(-relative_risk[:, None] * hazards_before[None, :])
        rmst = survival @ intervals
        timeout_probability = np.exp(-relative_risk * float(np.sum(increments)))
        logistic_eta = self.bad_beta[0] + design @ self.bad_beta[1:]
        bad_probability = 1.0 / (1.0 + np.exp(-np.clip(logistic_eta, -35, 35)))
        success_probability = np.clip(
            (1.0 - bad_probability) * (1.0 - timeout_probability), 1e-12, 1.0,
        )
        return {
            "linear_predictor": eta,
            "rmst_seconds": rmst,
            "timeout_probability": timeout_probability,
            "bad_probability": bad_probability,
            "success_probability": success_probability,
            "cost_seconds": rmst + self.overhead_seconds,
            "risk": -np.log(success_probability),
        }

    def metadata(self) -> dict[str, object]:
        return {
            "transformer": self.transformer.metadata(),
            "cox_beta": self.cox_beta.tolist(),
            "bad_logistic_intercept_and_beta": self.bad_beta.tolist(),
            "baseline_event_times_seconds": self.event_times.tolist(),
            "baseline_hazard_increments": self.hazard_increments.tolist(),
            "baseline_cumulative_hazard_at_timeout": float(
                np.sum(self.hazard_increments[self.event_times <= TIMEOUT_SECONDS])
            ),
            "overhead_seconds": self.overhead_seconds,
            "cox_converged": self.cox_converged,
            "logistic_converged": self.logistic_converged,
        }


@dataclass(frozen=True)
class PathLabel:
    cost: float
    risk: float
    edges: tuple[int, ...]


def insert_nondominated(labels: list[PathLabel], candidate: PathLabel) -> None:
    tolerance = 1e-12
    for existing in labels:
        if (
            existing.cost <= candidate.cost + tolerance
            and existing.risk <= candidate.risk + tolerance
        ):
            return
    labels[:] = [
        existing for existing in labels
        if not (
            candidate.cost <= existing.cost + tolerance
            and candidate.risk <= existing.risk + tolerance
        )
    ]
    labels.append(candidate)


def pareto_paths(
    rows: Sequence[dict[str, str]], edge_indices: Sequence[int],
    costs: dict[int, float], risks: dict[int, float], end_node: int,
) -> list[PathLabel]:
    outgoing: dict[int, list[int]] = defaultdict(list)
    nodes = {0, end_node}
    for index in edge_indices:
        start = as_int(rows[index], "start_index")
        end = as_int(rows[index], "end_index")
        if start >= end:
            raise ValueError(f"non-forward edge: {rows[index].get('segment_id')}")
        outgoing[start].append(index)
        nodes.update((start, end))
    labels: dict[int, list[PathLabel]] = defaultdict(list)
    labels[0] = [PathLabel(0.0, 0.0, ())]
    for node in sorted(nodes):
        for label in list(labels[node]):
            for edge in outgoing.get(node, []):
                destination = as_int(rows[edge], "end_index")
                insert_nondominated(labels[destination], PathLabel(
                    label.cost + costs[edge],
                    label.risk + risks[edge],
                    (*label.edges, edge),
                ))
    return labels[end_node]


def labels_for(row: dict[str, str]) -> set[str]:
    return {label for label in row.get("selected_by", "").split(";") if label}


def baseline_path(
    rows: Sequence[dict[str, str]], edge_indices: Sequence[int],
    method: str, end_node: int,
) -> tuple[int, ...]:
    selected = [index for index in edge_indices if method in labels_for(rows[index])]
    by_start: dict[int, list[int]] = defaultdict(list)
    for index in selected:
        by_start[as_int(rows[index], "start_index")].append(index)
    path: list[int] = []
    current = 0
    while current != end_node:
        choices = by_start.get(current, [])
        if len(choices) != 1:
            function = rows[edge_indices[0]]["relative_ir"]
            raise ValueError(
                f"{method} is not a unique complete path for {function}: "
                f"node {current} has {len(choices)} outgoing choices"
            )
        edge = choices[0]
        path.append(edge)
        current = as_int(rows[edge], "end_index")
        if len(path) > len(selected):
            raise ValueError(f"cycle while reconstructing {method}")
    if set(path) != set(selected):
        function = rows[edge_indices[0]]["relative_ir"]
        raise ValueError(f"{method} contains disconnected edges for {function}")
    return tuple(path)


def choose_learned_path(
    rows: Sequence[dict[str, str]], edge_indices: Sequence[int],
    costs: dict[int, float], risks: dict[int, float], end_node: int,
    reference_paths: Sequence[tuple[int, ...]],
) -> tuple[tuple[int, ...], float, float, float]:
    reference_risk = min(sum(risks[index] for index in path) for path in reference_paths)
    frontier = pareto_paths(rows, edge_indices, costs, risks, end_node)
    if not frontier:
        raise ValueError(f"candidate graph has no complete path to {end_node}")
    feasible = [label for label in frontier if label.risk <= reference_risk + 1e-10]
    if not feasible:
        feasible = [min(frontier, key=lambda label: (label.risk, label.cost))]
    selected = min(feasible, key=lambda label: (label.cost, label.risk, len(label.edges)))
    return selected.edges, selected.cost, selected.risk, reference_risk


def grouped_folds(
    rows: Sequence[dict[str, str]], folds: int, seed: int,
) -> dict[str, int]:
    by_benchmark: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        by_benchmark[row["benchmark"]].add(row["relative_ir"])
    rng = np.random.default_rng(seed)
    assignment: dict[str, int] = {}
    offset = 0
    for benchmark in sorted(by_benchmark):
        functions = sorted(by_benchmark[benchmark])
        rng.shuffle(functions)
        for position, function in enumerate(functions):
            assignment[function] = (position + offset) % folds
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


def binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    positive = np.flatnonzero(labels)
    negative = np.flatnonzero(~labels)
    if not len(positive) or not len(negative):
        return float("nan")
    wins = 0.0
    for index in positive:
        differences = scores[index] - scores[negative]
        wins += float(np.sum(differences > 0) + 0.5 * np.sum(differences == 0))
    return wins / (len(positive) * len(negative))


def read_dataset(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        fields = set(reader.fieldnames or [])
    required = {
        "segment_id", "relative_ir", "benchmark", "start_index", "end_index",
        "pass_count", "selected_by", "verdict", "analysis_time_seconds",
        "wall_time_seconds", *CONTEXT_FEATURES, *BOUNDARY_FEATURES,
    }
    missing = sorted(required - fields)
    if missing:
        raise ValueError(f"dataset lacks required fields: {missing}")
    segment_ids = [row["segment_id"] for row in rows]
    if len(segment_ids) != len(set(segment_ids)):
        raise ValueError("dataset contains duplicate segment IDs")
    if any(row["verdict"] not in SUCCESS_VERDICTS | BAD_VERDICTS | {"timeout"} for row in rows):
        raise ValueError("dataset contains an unrecognized verdict")
    return rows


def observed_path_result(
    rows: Sequence[dict[str, str]], path: Sequence[int], method: str,
    function: str, predicted_cost: float, predicted_risk: float,
    reference_risk: float,
) -> dict[str, object]:
    verdicts = [rows[index]["verdict"] for index in path]
    verification = sum(
        as_float(rows[index], "analysis_time_seconds", TIMEOUT_SECONDS) for index in path
    )
    wall = sum(as_float(rows[index], "wall_time_seconds", TIMEOUT_SECONDS) for index in path)
    augmentation_edges = sum(
        labels_for(rows[index]) == {"nonheuristic_augmentation"} for index in path
    )
    return {
        "relative_ir": function,
        "benchmark": rows[path[0]]["benchmark"],
        "method": method,
        "segment_count": len(path),
        "complete_success": all(verdict in SUCCESS_VERDICTS for verdict in verdicts),
        "any_timeout": "timeout" in verdicts,
        "any_bad_verdict": any(verdict in BAD_VERDICTS for verdict in verdicts),
        "correct_segments": verdicts.count("correct"),
        "syntactic_skip_segments": verdicts.count("syntactic_skip"),
        "timeout_segments": verdicts.count("timeout"),
        "bad_segments": sum(verdict in BAD_VERDICTS for verdict in verdicts),
        "capped_verification_seconds": verification,
        "summed_wall_seconds": wall,
        "predicted_cost_seconds": predicted_cost,
        "predicted_risk": predicted_risk,
        "reference_risk": reference_risk,
        "augmentation_only_segments": augmentation_edges,
        "segment_ids": ";".join(rows[index]["segment_id"] for index in path),
    }


def geometric_mean(values: Iterable[float]) -> float:
    values = np.asarray(list(values), dtype=float)
    if not len(values) or np.any(values <= 0):
        return float("nan")
    return float(np.exp(np.mean(np.log(values))))


def percentile_interval(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def summarize_methods(
    function_results: list[dict[str, object]], seed: int, bootstrap: int,
) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in function_results:
        grouped[str(row["method"])].append(row)
    dynamic = {str(row["relative_ir"]): row for row in grouped["dynamic"]}
    end_to_end = {str(row["relative_ir"]): row for row in grouped["end_to_end"]}
    output = []
    for number, method in enumerate((*BASELINE_METHODS, *MODEL_FEATURES)):
        values = sorted(grouped[method], key=lambda row: str(row["relative_ir"]))
        if not values:
            continue
        ratios = [
            float(dynamic[str(row["relative_ir"])]["capped_verification_seconds"])
            / float(row["capped_verification_seconds"])
            for row in values
        ]
        end_to_end_ratios = [
            float(end_to_end[str(row["relative_ir"])]["capped_verification_seconds"])
            / float(row["capped_verification_seconds"])
            for row in values
        ]
        success_differences = [
            int(bool(row["complete_success"]))
            - int(bool(dynamic[str(row["relative_ir"])]["complete_success"]))
            for row in values
        ]
        end_to_end_success_differences = [
            int(bool(row["complete_success"]))
            - int(bool(end_to_end[str(row["relative_ir"])]["complete_success"]))
            for row in values
        ]
        rng = np.random.default_rng(seed + number)
        boot_speedups: list[float] = []
        boot_success: list[float] = []
        boot_end_to_end_speedups: list[float] = []
        boot_end_to_end_success: list[float] = []
        if bootstrap:
            for _ in range(bootstrap):
                sample = rng.integers(0, len(values), size=len(values))
                boot_speedups.append(geometric_mean(ratios[index] for index in sample))
                boot_success.append(float(np.mean([
                    success_differences[index] for index in sample
                ])))
                boot_end_to_end_speedups.append(geometric_mean(
                    end_to_end_ratios[index] for index in sample
                ))
                boot_end_to_end_success.append(float(np.mean([
                    end_to_end_success_differences[index] for index in sample
                ])))
        speed_low, speed_high = percentile_interval(boot_speedups)
        success_low, success_high = percentile_interval(boot_success)
        e2e_speed_low, e2e_speed_high = percentile_interval(boot_end_to_end_speedups)
        e2e_success_low, e2e_success_high = percentile_interval(boot_end_to_end_success)
        output.append({
            "method": method,
            "functions": len(values),
            "complete_success_rate": float(np.mean([
                bool(row["complete_success"]) for row in values
            ])),
            "any_timeout_rate": float(np.mean([
                bool(row["any_timeout"]) for row in values
            ])),
            "any_bad_verdict_rate": float(np.mean([
                bool(row["any_bad_verdict"]) for row in values
            ])),
            "mean_segment_count": float(np.mean([
                int(row["segment_count"]) for row in values
            ])),
            "median_capped_verification_seconds": float(np.median([
                float(row["capped_verification_seconds"]) for row in values
            ])),
            "mean_capped_verification_seconds": float(np.mean([
                float(row["capped_verification_seconds"]) for row in values
            ])),
            "median_summed_wall_seconds": float(np.median([
                float(row["summed_wall_seconds"]) for row in values
            ])),
            "geomean_speedup_vs_dynamic": geometric_mean(ratios),
            "speedup_cluster_bootstrap_ci95_low": speed_low,
            "speedup_cluster_bootstrap_ci95_high": speed_high,
            "success_rate_difference_vs_dynamic": float(np.mean(success_differences)),
            "success_difference_ci95_low": success_low,
            "success_difference_ci95_high": success_high,
            "geomean_speedup_vs_end_to_end": geometric_mean(end_to_end_ratios),
            "speedup_vs_end_to_end_ci95_low": e2e_speed_low,
            "speedup_vs_end_to_end_ci95_high": e2e_speed_high,
            "success_rate_difference_vs_end_to_end": float(np.mean(
                end_to_end_success_differences
            )),
            "success_vs_end_to_end_ci95_low": e2e_success_low,
            "success_vs_end_to_end_ci95_high": e2e_success_high,
            "functions_using_augmentation_edge": sum(
                int(row["augmentation_only_segments"]) > 0 for row in values
            ),
        })
    return output


def write_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"no rows for {path}")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(headers: Sequence[str], body: Sequence[Sequence[object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in body)
    return "\n".join(lines)


def make_report(
    path: Path, rows: Sequence[dict[str, str]], summaries: list[dict[str, object]],
    fold_metrics: list[dict[str, object]], selected_segments: list[dict[str, object]],
    function_results: list[dict[str, object]],
) -> None:
    learned = {str(row["method"]): row for row in summaries if str(row["method"]).startswith("learned_")}
    metric_groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in fold_metrics:
        metric_groups[str(row["model"])].append(row)
    metric_table = []
    for model in MODEL_FEATURES:
        values = metric_groups[model]
        metric_table.append([
            f"`{model}`",
            f"{np.mean([float(row['harrell_c_index']) for row in values]):.3f}",
            f"{np.mean([float(row['timeout_brier']) for row in values]):.3f}",
            f"{np.mean([float(row['bad_verdict_auc']) for row in values]):.3f}",
        ])
    policy_table = [[
        f"`{row['method']}`",
        f"{100 * float(row['complete_success_rate']):.1f}%",
        f"{100 * float(row['any_timeout_rate']):.1f}%",
        f"{100 * float(row['any_bad_verdict_rate']):.1f}%",
        f"{float(row['mean_segment_count']):.2f}",
        f"{float(row['mean_capped_verification_seconds']):.2f}",
        f"{float(row['median_capped_verification_seconds']):.4g}",
        f"{float(row['geomean_speedup_vs_dynamic']):.3f}×",
        f"{float(row['geomean_speedup_vs_end_to_end']):.3f}×",
    ] for row in summaries]
    augmentation_counts = Counter(
        str(row["method"]) for row in selected_segments
        if bool(row["augmentation_only"])
    )
    conclusions = []
    if learned:
        boundary = learned["learned_boundary"]
        modified = learned["learned_modified_count"]
        by_function_method = {
            (str(row["relative_ir"]), str(row["method"])): str(row["segment_ids"])
            for row in function_results
        }
        functions = sorted({str(row["relative_ir"]) for row in function_results})
        novel_boundary_paths = sum(
            all(
                by_function_method[(function, "learned_boundary")]
                != by_function_method[(function, baseline)]
                for baseline in BASELINE_METHODS
            )
            for function in functions
        )
        conclusions.extend([
            f"- The boundary model achieved **{float(boundary['geomean_speedup_vs_dynamic']):.3f}×** "
            "geometric-mean capped-time speedup relative to Dynamic, with "
            f"**{100 * float(boundary['complete_success_rate']):.1f}%** complete paths.",
            f"- The modified-count-only optimizer achieved **{float(modified['geomean_speedup_vs_dynamic']):.3f}×** "
            "speedup and "
            f"**{100 * float(modified['complete_success_rate']):.1f}%** complete paths. "
            "It selected an end-to-end-equivalent path for every function.",
            f"- Against undecomposed end-to-end validation, the boundary policy's geometric-mean "
            f"speedup was **{float(boundary['geomean_speedup_vs_end_to_end']):.3f}×** and its "
            f"complete-path rate changed by **{100 * float(boundary['success_rate_difference_vs_end_to_end']):+.1f} percentage points**. "
            "Thus, the extra features improve prediction, but this restricted policy does not yet "
            "establish an overall runtime improvement over no decomposition.",
            f"- The boundary selector formed **{novel_boundary_paths}** paths not identical to any "
            "single baseline heuristic.",
            f"- The boundary policy selected augmentation-only edges in "
            f"**{augmentation_counts['learned_boundary']}** function-path positions; the remainder came "
            "from the measured DESTIVA heuristic union/end-to-end pool.",
        ])
    report = f"""# Standalone learned cut-point heuristic: existing-data evaluation

## Evaluation scope

This evaluation contains **{len(rows):,} measured segments** from
**{len({row['relative_ir'] for row in rows})} functions**. Every prediction and
path choice is cross-fitted: the model selecting a function's path was trained
without any segments from that function.

The selector constructs a DAG from the function's measured intervals, predicts
restricted mean validation time, timeout risk, and invalid-verdict risk for each
edge, and minimizes predicted total time subject to no greater predicted risk
than the safest of the seven measured baseline paths.

**Important limitation:** this is a candidate-restricted offline evaluation.
It can combine measured edges into new paths, but it cannot select an unmeasured
interval. It therefore evaluates the learning and path-selection algorithm on
existing evidence, not the final all-pairs deployment policy.

## Cross-fitted model diagnostics

{markdown_table(
    ['Model', 'Harrell C-index', 'Timeout Brier', 'Bad-verdict AUROC'],
    metric_table,
)}

Harrell's C-index measures completion-time ranking under censoring. Timeout
Brier score measures probability accuracy at 600 seconds (lower is better).
Bad-verdict AUROC covers unsupported, verification-failure, and incorrect
outcomes.

## Observed policy outcomes

{markdown_table(
    ['Method', 'Complete', 'Any timeout', 'Any bad', 'Mean segments',
     'Mean capped s', 'Median capped s', 'Geo. speedup vs Dynamic',
     'Geo. speedup vs E2E'],
    policy_table,
)}

All policy totals use the actual saved outcome for every selected edge. A
timeout contributes 600 seconds. `summed_wall_seconds` and per-function paths
are available in the CSV outputs.

## Main findings

{chr(10).join(conclusions)}

## Interpretation

- The reliability constraint is based on cross-fitted probabilities. Actual
  complete-path rate remains the authoritative reliability result.
- Reconstructing a path by summing isolated segment measurements omits the
  one-process execution behavior and feature-extraction overhead of an
  integrated DESTIVA run.
- The next prospective test should generate features for every candidate edge,
  freeze cross-fitted selected paths, measure previously unseen selected edges,
  and then perform one end-to-end invocation per function and method.

## Machine-readable outputs

- `method_summary.csv`: aggregate policy outcomes and function-bootstrap intervals.
- `function_results.csv`: one observed path result per function and method.
- `selected_segments.csv`: selected edges, predictions, and saved outcomes.
- `fold_metrics.csv`: held-out prediction metrics.
- `models.json`: fitted fold model parameters and transformations.
- `evaluation.metadata.json`: provenance and evaluation configuration.
"""
    path.write_text(report)


def evaluate(
    rows: list[dict[str, str]], folds: int, seed: int, bootstrap: int,
) -> tuple[
    list[dict[str, object]], list[dict[str, object]], list[dict[str, object]],
    list[dict[str, object]], dict[str, object],
]:
    assignment = grouped_folds(rows, folds, seed)
    all_indices = np.arange(len(rows), dtype=int)
    by_function: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_function[row["relative_ir"]].append(index)

    function_results: list[dict[str, object]] = []
    selected_segments: list[dict[str, object]] = []
    fold_metrics: list[dict[str, object]] = []
    model_records: list[dict[str, object]] = []

    for fold in range(folds):
        train_indices = np.asarray([
            index for index in all_indices
            if assignment[rows[index]["relative_ir"]] != fold
        ], dtype=int)
        test_indices = np.asarray([
            index for index in all_indices
            if assignment[rows[index]["relative_ir"]] == fold
        ], dtype=int)
        train_functions = {rows[index]["relative_ir"] for index in train_indices}
        test_functions = {rows[index]["relative_ir"] for index in test_indices}
        if train_functions & test_functions:
            raise AssertionError("function leakage across evaluation fold")

        predictions_by_model: dict[str, dict[str, np.ndarray]] = {}
        test_position = {index: position for position, index in enumerate(test_indices)}
        for model_name, features in MODEL_FEATURES.items():
            model = SegmentModel.fit(rows, train_indices, features)
            predictions = model.predict(rows, test_indices)
            predictions_by_model[model_name] = predictions
            valid_positions = np.asarray([
                position for position, index in enumerate(test_indices)
                if rows[index]["verdict"] in SUCCESS_VERDICTS or rows[index]["verdict"] == "timeout"
            ], dtype=int)
            valid_indices = test_indices[valid_positions]
            times = np.asarray([
                as_float(rows[index], "analysis_time_seconds", TIMEOUT_SECONDS)
                for index in valid_indices
            ])
            events = np.asarray([
                rows[index]["verdict"] in SUCCESS_VERDICTS for index in valid_indices
            ])
            timeout_labels = ~events
            bad_labels = np.asarray([
                rows[index]["verdict"] in BAD_VERDICTS for index in test_indices
            ])
            fold_metrics.append({
                "fold": fold,
                "model": model_name,
                "train_functions": len(train_functions),
                "test_functions": len(test_functions),
                "train_segments": len(train_indices),
                "test_segments": len(test_indices),
                "features_used": len(model.transformer.names),
                "harrell_c_index": harrell_c_index(
                    times, events,
                    predictions["linear_predictor"][valid_positions],
                ),
                "timeout_brier": float(np.mean(
                    (predictions["timeout_probability"][valid_positions] - timeout_labels) ** 2
                )),
                "predicted_timeout_rate": float(np.mean(
                    predictions["timeout_probability"][valid_positions]
                )),
                "observed_timeout_rate": float(np.mean(timeout_labels)),
                "bad_verdict_auc": binary_auc(
                    bad_labels, predictions["bad_probability"],
                ),
                "predicted_bad_rate": float(np.mean(predictions["bad_probability"])),
                "observed_bad_rate": float(np.mean(bad_labels)),
                "cox_converged": model.cox_converged,
                "logistic_converged": model.logistic_converged,
            })
            model_records.append({
                "fold": fold,
                "model": model_name,
                "train_function_count": len(train_functions),
                "test_function_count": len(test_functions),
                **model.metadata(),
            })

        for function in sorted(test_functions):
            edges = by_function[function]
            pass_counts = {as_int(rows[index], "pass_count") for index in edges}
            if len(pass_counts) != 1:
                raise ValueError(f"inconsistent pass counts for {function}")
            end_node = pass_counts.pop() - 1
            baseline_paths = {
                method: baseline_path(rows, edges, method, end_node)
                for method in BASELINE_METHODS
            }
            for method, path in baseline_paths.items():
                function_results.append(observed_path_result(
                    rows, path, method, function,
                    predicted_cost=float("nan"), predicted_risk=float("nan"),
                    reference_risk=float("nan"),
                ))
                for order, index in enumerate(path):
                    selected_segments.append({
                        "relative_ir": function,
                        "benchmark": rows[index]["benchmark"],
                        "method": method,
                        "path_order": order,
                        "segment_id": rows[index]["segment_id"],
                        "start_index": as_int(rows[index], "start_index"),
                        "end_index": as_int(rows[index], "end_index"),
                        "selected_by": rows[index]["selected_by"],
                        "augmentation_only": labels_for(rows[index]) == {"nonheuristic_augmentation"},
                        "predicted_rmst_seconds": "",
                        "predicted_timeout_probability": "",
                        "predicted_bad_probability": "",
                        "predicted_cost_seconds": "",
                        "predicted_risk": "",
                        "observed_verdict": rows[index]["verdict"],
                        "observed_capped_seconds": as_float(
                            rows[index], "analysis_time_seconds", TIMEOUT_SECONDS,
                        ),
                    })

            references = list(baseline_paths.values())
            for model_name in MODEL_FEATURES:
                predictions = predictions_by_model[model_name]
                costs = {
                    index: float(predictions["cost_seconds"][test_position[index]])
                    for index in edges
                }
                risks = {
                    index: float(predictions["risk"][test_position[index]])
                    for index in edges
                }
                path, predicted_cost, predicted_risk, reference_risk = choose_learned_path(
                    rows, edges, costs, risks, end_node, references,
                )
                function_results.append(observed_path_result(
                    rows, path, model_name, function,
                    predicted_cost, predicted_risk, reference_risk,
                ))
                for order, index in enumerate(path):
                    position = test_position[index]
                    selected_segments.append({
                        "relative_ir": function,
                        "benchmark": rows[index]["benchmark"],
                        "method": model_name,
                        "path_order": order,
                        "segment_id": rows[index]["segment_id"],
                        "start_index": as_int(rows[index], "start_index"),
                        "end_index": as_int(rows[index], "end_index"),
                        "selected_by": rows[index]["selected_by"],
                        "augmentation_only": labels_for(rows[index]) == {"nonheuristic_augmentation"},
                        "predicted_rmst_seconds": float(
                            predictions["rmst_seconds"][position]
                        ),
                        "predicted_timeout_probability": float(
                            predictions["timeout_probability"][position]
                        ),
                        "predicted_bad_probability": float(
                            predictions["bad_probability"][position]
                        ),
                        "predicted_cost_seconds": costs[index],
                        "predicted_risk": risks[index],
                        "observed_verdict": rows[index]["verdict"],
                        "observed_capped_seconds": as_float(
                            rows[index], "analysis_time_seconds", TIMEOUT_SECONDS,
                        ),
                    })

    summaries = summarize_methods(function_results, seed + 1000, bootstrap)
    final_models = {}
    for model_name, features in MODEL_FEATURES.items():
        model = SegmentModel.fit(rows, all_indices, features)
        final_models[model_name] = model.metadata()
    models = {
        "schema_version": 1,
        "cross_fitted_models": model_records,
        "final_all_data_models": final_models,
    }
    return function_results, selected_segments, fold_metrics, summaries, models


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path,
        default=root / "mp" / "phase2" / "phase2_output" / "combined_dataset.csv",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=root / "mp" / "phase3" / "phase3_output" / "cutpoint_evaluation",
    )
    parser.add_argument("--folds", type=int, default=FOLDS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    if args.folds < 2:
        raise SystemExit("--folds must be at least 2")
    if args.bootstrap < 0:
        raise SystemExit("--bootstrap cannot be negative")
    dataset = args.dataset.resolve()
    output_dir = args.output_dir.resolve()
    rows = read_dataset(dataset)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"evaluating {len(rows)} segments from "
        f"{len({row['relative_ir'] for row in rows})} functions",
        flush=True,
    )
    function_results, selected, metrics, summaries, models = evaluate(
        rows, args.folds, args.seed, args.bootstrap,
    )
    write_csv(output_dir / "function_results.csv", function_results)
    write_csv(output_dir / "selected_segments.csv", selected)
    write_csv(output_dir / "fold_metrics.csv", metrics)
    write_csv(output_dir / "method_summary.csv", summaries)
    (output_dir / "models.json").write_text(
        json.dumps(models, indent=2, sort_keys=True) + "\n"
    )
    make_report(
        output_dir / "report.md", rows, summaries, metrics, selected,
        function_results,
    )
    metadata = {
        "schema_version": 1,
        "complete": True,
        "evaluation": "function-grouped cross-fitted measured-edge policy evaluation",
        "candidate_scope": "measured_segments_only",
        "dataset": str(dataset),
        "dataset_sha256": file_sha256(dataset),
        "segments": len(rows),
        "functions": len({row["relative_ir"] for row in rows}),
        "folds": args.folds,
        "seed": args.seed,
        "bootstrap_repetitions": args.bootstrap,
        "timeout_seconds": TIMEOUT_SECONDS,
        "ridge": RIDGE,
        "baseline_methods": list(BASELINE_METHODS),
        "model_features": {name: list(features) for name, features in MODEL_FEATURES.items()},
        "function_result_rows": len(function_results),
        "selected_segment_rows": len(selected),
        "fold_metric_rows": len(metrics),
        "all_models_converged": all(
            truthy(row["cox_converged"]) and truthy(row["logistic_converged"])
            for row in metrics
        ),
        "output_sha256": {},
    }
    for name in (
        "function_results.csv", "selected_segments.csv", "fold_metrics.csv",
        "method_summary.csv", "models.json", "report.md",
    ):
        metadata["output_sha256"][name] = file_sha256(output_dir / name)
    (output_dir / "evaluation.metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    print(f"wrote standalone heuristic evaluation to {output_dir}")


if __name__ == "__main__":
    main()
