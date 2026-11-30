#!/usr/bin/env python3
"""Audit a Phase 3 model-guided manifest, frozen paths, and optional results."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PHASE2 = ROOT / "mp" / "phase2"
sys.path.insert(0, str(PHASE2))

from collect_live import (  # noqa: E402
    file_sha256,
    load_excluded_segments,
    text_sha256,
)
from phase2_common import read_jsonl, segment_id  # noqa: E402
from run_segments import MEASUREMENT_METHOD, load_live_manifest  # noqa: E402

from collect_model_guided import SELECTION_POLICY  # noqa: E402


def table(headers: list[str], rows: list[list[object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def finite_prediction(edge: dict[str, object]) -> bool:
    required = (
        "rmst_seconds", "timeout_probability", "bad_probability",
        "success_probability", "cost_seconds", "risk",
    )
    try:
        values = [float(edge[name]) for name in required]
    except (KeyError, TypeError, ValueError):
        return False
    return all(math.isfinite(value) for value in values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--exclude-manifest", type=Path, action="append", required=True)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.root = args.root.resolve()
    args.manifest = args.manifest.resolve()
    args.exclude_manifest = [path.resolve() for path in args.exclude_manifest]
    args.results = args.results.resolve() if args.results else None
    args.output = args.output.resolve()

    checks: list[str] = []
    try:
        manifest_rows, manifest_digest = load_live_manifest(args.manifest, args.root)
    except (OSError, ValueError) as error:
        manifest_rows = read_jsonl(args.manifest)
        manifest_digest = "invalid"
        checks.append(f"Live manifest validation failed: {error}")
    metadata_path = args.manifest.with_suffix(".metadata.json")
    metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
    if not metadata.get("complete") or metadata.get("errors"):
        checks.append("Manifest metadata reports an incomplete collection.")
    if metadata.get("selection_policy") != SELECTION_POLICY:
        checks.append("Manifest metadata does not identify the model-guided selection policy.")
    try:
        excluded, _ = load_excluded_segments(args.exclude_manifest)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        excluded = set()
        checks.append(f"Exclusion manifest validation failed: {error}")

    profiles_path = Path(str(metadata.get("profiles", "")))
    if not profiles_path.is_file():
        profiles_path = args.manifest.parent / profiles_path.name
    profiles = read_jsonl(profiles_path)
    if not profiles_path.is_file() or metadata.get("profiles_sha256") != file_sha256(profiles_path):
        checks.append("Profile file is unavailable or does not match manifest metadata.")

    provenance_defaults = {
        "models": ROOT / "mp" / "phase3" / "phase3_output"
        / "cutpoint_evaluation" / "models.json",
        "evaluation_metadata": ROOT / "mp" / "phase3" / "phase3_output"
        / "cutpoint_evaluation" / "evaluation.metadata.json",
    }
    for path_key, hash_key in (
        ("models", "models_sha256"),
        ("evaluation_metadata", "evaluation_metadata_sha256"),
    ):
        provenance_path = Path(str(metadata.get(path_key, "")))
        if not provenance_path.is_file():
            provenance_path = provenance_defaults[path_key]
        if (
            not provenance_path.is_file()
            or metadata.get(hash_key) != file_sha256(provenance_path)
        ):
            checks.append(
                f"Selection-model provenance file {path_key!r} is unavailable or modified."
            )
    profile_by_ir = {str(row.get("relative_ir", "")): row for row in profiles}
    if len(profile_by_ir) != len(profiles) or "" in profile_by_ir:
        checks.append("Profiles contain an empty or duplicate function identity.")

    manifest_by_ir: dict[str, dict[tuple[int, int], dict[str, object]]] = defaultdict(dict)
    overlaps = 0
    bad_profile_digest = 0
    for row in manifest_rows:
        relative_ir = str(row.get("relative_ir", ""))
        pair = (int(row.get("start_index", -1)), int(row.get("end_index", -1)))
        manifest_by_ir[relative_ir][pair] = row
        overlaps += (relative_ir, *pair) in excluded
        profile = profile_by_ir.get(relative_ir)
        if profile is None:
            bad_profile_digest += 1
        else:
            digest = text_sha256(json.dumps(profile, sort_keys=True) + "\n")
            bad_profile_digest += row.get("profile_record_sha256") != digest

    invalid_paths = 0
    invalid_predictions = 0
    path_counts: Counter[str] = Counter()
    planned_new: set[tuple[str, int, int]] = set()
    planned_membership: dict[tuple[str, int, int], set[str]] = defaultdict(set)
    for relative_ir, profile in profile_by_ir.items():
        pass_count = int(profile.get("pass_count", 0))
        plans = profile.get("model_guided_paths", [])
        if not isinstance(plans, list) or not plans:
            invalid_paths += 1
            continue
        for plan in plans:
            name = str(plan.get("name", ""))
            path_counts[str(plan.get("kind", "missing"))] += 1
            edges = plan.get("edges", [])
            current = 0
            valid = bool(name and edges)
            for edge in edges:
                start = int(edge.get("start_index", -1))
                end = int(edge.get("end_index", -1))
                pair = (start, end)
                identity = (relative_ir, start, end)
                valid &= start == current and 0 <= start < end < pass_count
                valid &= edge.get("segment_id") == segment_id(relative_ir, start, end)
                measured = identity in excluded
                selected = pair in manifest_by_ir.get(relative_ir, {})
                valid &= bool(edge.get("previously_measured")) == measured
                valid &= bool(edge.get("selected_in_batch")) == selected
                valid &= measured != selected
                invalid_predictions += not finite_prediction(edge)
                if selected:
                    planned_new.add(identity)
                    planned_membership[identity].add(name)
                current = end
            valid &= current == pass_count - 1
            invalid_paths += not valid

    manifest_identities = {
        (relative_ir, start, end)
        for relative_ir, rows in manifest_by_ir.items()
        for start, end in rows
    }
    unplanned = manifest_identities - planned_new
    missing_planned = planned_new - manifest_identities
    membership_mismatches = 0
    for relative_ir, start, end in manifest_identities:
        row = manifest_by_ir[relative_ir][(start, end)]
        membership_mismatches += set(row.get("selected_by", [])) != planned_membership[
            (relative_ir, start, end)
        ]

    result_rows = read_jsonl(args.results) if args.results else []
    missing_results: set[str] = set()
    unexpected_results: set[str] = set()
    duplicate_run_ids = 0
    invalid_measurements = 0
    digest_mismatches = 0
    verdicts: Counter[str] = Counter()
    if args.results:
        manifest_ids = {str(row.get("segment_id", "")) for row in manifest_rows}
        result_segment_ids = {str(row.get("segment_id", "")) for row in result_rows}
        missing_results = manifest_ids - result_segment_ids
        unexpected_results = result_segment_ids - manifest_ids
        run_ids = [str(row.get("run_id", "")) for row in result_rows]
        duplicate_run_ids = sum(
            count - 1 for count in Counter(run_ids).values() if count > 1
        ) + sum(not value for value in run_ids)
        for row in result_rows:
            outcome = row.get("outcome", {})
            verdicts[str(outcome.get("verdict", "missing"))] += 1
            invalid_measurements += not bool(outcome.get("measurement_valid"))
            digest_mismatches += row.get("manifest_sha256") != manifest_digest
            if row.get("measurement_method") != MEASUREMENT_METHOD:
                invalid_measurements += 1

    if overlaps:
        checks.append("The new manifest repeats previously measured segments.")
    if bad_profile_digest:
        checks.append("Some manifest records do not match their profile record.")
    if invalid_paths:
        checks.append("Some frozen path plans are incomplete or internally inconsistent.")
    if invalid_predictions:
        checks.append("Some planned edges lack finite model predictions.")
    if unplanned or missing_planned:
        checks.append("The manifest and frozen path-plan union disagree.")
    if membership_mismatches:
        checks.append("Some selected_by memberships disagree with frozen path plans.")
    if missing_results:
        checks.append("Result collection is incomplete.")
    if unexpected_results or duplicate_run_ids:
        checks.append("Results contain unknown segments or duplicate/empty run IDs.")
    if invalid_measurements or digest_mismatches:
        checks.append("Results contain invalid measurements or manifest digest mismatches.")

    status = "FAIL" if checks else "PASS"
    benchmark_counts = Counter(str(row.get("benchmark", "missing")) for row in manifest_rows)
    lines = [
        "# DESTIVA Phase 3 model-guided quality-control report", "",
        f"**QC status: {status}**", "",
        "## Structural status", "",
        f"- Model-guided profiles: **{len(profiles)}**",
        f"- New manifest segments: **{len(manifest_rows)}**",
        f"- Previously measured overlap: **{overlaps}**",
        f"- Frozen complete paths: **{sum(path_counts.values())}**",
        f"- Invalid frozen paths: **{invalid_paths}**",
        f"- Invalid edge predictions: **{invalid_predictions}**",
        f"- Unplanned manifest segments: **{len(unplanned)}**",
        f"- Planned segments absent from manifest: **{len(missing_planned)}**",
        f"- Membership mismatches: **{membership_mismatches}**", "",
        "## Path kinds", "",
        table(["Kind", "Paths"], [[key, value] for key, value in sorted(path_counts.items())]), "",
        "## Benchmark coverage", "",
        table(
            ["Benchmark", "New segments"],
            [[key, value] for key, value in sorted(benchmark_counts.items())],
        ), "",
    ]
    if args.results:
        lines.extend([
            "## Result status", "",
            f"- Result records: **{len(result_rows)}**",
            f"- Missing results: **{len(missing_results)}**",
            f"- Unexpected results: **{len(unexpected_results)}**",
            f"- Duplicate/empty run IDs: **{duplicate_run_ids}**",
            f"- Invalid measurements: **{invalid_measurements}**",
            f"- Manifest digest mismatches: **{digest_mismatches}**", "",
            table(["Verdict", "Runs"], [[key, value] for key, value in sorted(verdicts.items())]), "",
        ])
    lines.extend(["## Checks requiring attention", ""])
    lines.extend(f"- {item}" for item in checks or ["No structural collection problems detected."])
    lines.append("")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines))
    print(f"wrote {args.output} (status={status})")
    if checks:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
