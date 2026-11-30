# Phase 3: learned temporal cut-point heuristic

Phase 3 turns the Phase 2 segment-level findings into a standalone temporal
decomposition policy. It contains both the original offline evaluation and a
prospective collector for gathering the additional measurements needed to
improve that policy.

The offline evaluation consumes the harmonized Phase 2 dataset, learns a
timeout-aware segment cost model, and reconstructs complete validation paths.
The prospective collector invokes LLVM, scores every possible pass interval
using only cheap features available before validation, freezes model-guided
complete paths, and emits an exact-snapshot manifest for the existing Phase 2
Alive2 runner. It does not modify DESTIVA itself.

## Input

First run the Phase 2 statistical analysis so that this file exists:

```text
mp/phase2/phase2_output/combined_dataset.csv
```

The dataset contains 6,275 measured intervals from 300 functions, including
the complete six-heuristic DESTIVA union, end-to-end baselines, and the
non-heuristic augmentation cohort.

## Algorithm

For each function, the policy represents IR snapshots as nodes in a directed
acyclic graph and measured validation intervals as edges. A path from the
initial snapshot to the final snapshot is a temporal decomposition.

The implementation evaluates two feature models:

- `learned_modified_count` uses only total modified-instruction count.
- `learned_boundary` adds segment context and source/target IR, CFG,
  dependency, memory, call, and PHI characteristics.

Each model contains:

1. a ridge Cox model with a Breslow baseline hazard, used to estimate
   timeout-aware restricted mean validation time and the probability of
   exceeding 600 seconds;
2. a regularized logistic model for unsupported, verification-failure, or
   incorrect outcomes; and
3. a Pareto path optimizer that minimizes predicted total time while requiring
   predicted path risk no greater than the safest measured baseline path for
   the function.

Evaluation uses five-fold function-grouped cross-fitting. Every path is chosen
by a model trained without any segment from that function. These folds are
analytical resamples only; the outputs do not establish permanent per-function
training, validation, or test assignments.

## Run

From the repository root:

```sh
python3 mp/phase3/cutpoint_heuristic.py
```

Optional arguments include `--dataset`, `--output-dir`, `--folds`, `--seed`,
and `--bootstrap`. The default output directory is:

```text
mp/phase3/phase3_output/cutpoint_evaluation
```

## Current results

The boundary model improves held-out segment prediction over modified count
alone:

| Model | Harrell C-index | Timeout Brier | Bad-verdict AUROC |
| --- | ---: | ---: | ---: |
| Modified count | 0.773 | 0.136 | 0.539 |
| Boundary/CFG/dependency | 0.834 | 0.111 | 0.788 |

The learned boundary policy completes 52.0% of function paths and obtains a
1.452x geometric-mean capped-time speedup over DESTIVA Dynamic. Against
undecomposed end-to-end validation its speedup is 0.957x, with a 95% bootstrap
interval of 0.795x to 1.145x. Thus the added characteristics improve prediction
and beat Dynamic in this reconstruction, but the existing-data evaluation does
not establish a runtime improvement over no decomposition.

The modified-count-only optimizer chooses an end-to-end-equivalent path for
all 300 functions. The boundary model constructs 15 paths that are not
identical to any one baseline heuristic. It selects no augmentation-only edge;
those sparse sampled edges do not form useful lower-risk complete paths in the
measured candidate graph.

See [phase3_output/cutpoint_evaluation/report.md](phase3_output/cutpoint_evaluation/report.md)
for the complete interpretation.

## Outputs

- `report.md` summarizes model diagnostics, policy comparisons, and limits.
- `method_summary.csv` contains aggregate outcomes and function-bootstrap
  confidence intervals.
- `function_results.csv` contains one reconstructed result per function and
  method.
- `selected_segments.csv` records each selected edge, cross-fitted prediction,
  and observed outcome.
- `fold_metrics.csv` contains held-out model diagnostics.
- `models.json` contains the cross-fitted and final all-data transformations,
  coefficients, and Breslow baseline hazards.
- `evaluation.metadata.json` records configuration and file hashes.

## Model-guided data collection

The existing 6,275 measurements cover only a small fraction of all possible
pass intervals. `collect_model_guided.py` expands the data without attempting
an infeasible exhaustive population:

- It verifies all four prior schema-v3 manifests and their pass-trace
  identities, then never emits an interval already measured there.
- It traces each of the same 300 functions and extracts boundary features from
  the live post-pass IR states.
- It reconstructs the saved five-fold model. Each function is scored by the
  model that was trained without that function's earlier measurements.
- It scores all candidate intervals in bounded batches. Validation outcomes,
  solver statistics, and other unavailable future information are not inputs.
- It freezes a reliability-constrained path, fastest and safest alternatives,
  local cut-point perturbations, and two-edge calibration bridges near the
  model's timeout boundary. Previously measured edges can complete a path, but
  only new edges are placed in the validation manifest.
- It caps the union at 12 new intervals per function by default. The frozen
  path plans and their pre-measurement predictions remain in the profile file,
  so the prospective policy can be evaluated after outcomes arrive.

Selection is deterministic and measurements are neither repeated nor assigned
to permanent train/validation/test partitions.

### Server prerequisites

Use the native Ubuntu 24.04 setup in the Phase 2 README. In particular,
`llvm-project/build/bin/opt` and `alive2-decomp/build/alive-tv` must exist, the
instruction-tracking patch and `quiet-tracking-output.patch` must be present in
the LLVM build, and the following four completed batches must be under
`mp/phase2/work` together with their metadata, profiles, and snapshots:

```text
pilot_v3
scale300_additional_v3
heuristic_completion_v3
nonheuristic_augmentation_v3
```

The scripts create the ignored `mp/phase3/work` output directory when needed.

### Smoke test

This traces and scores two functions but does not invoke Alive2:

```sh
python3 mp/phase3/collect_model_guided.py \
  --limit-functions 2 \
  --exclude-manifest mp/phase2/work/pilot_v3_manifest.jsonl \
  --exclude-manifest mp/phase2/work/scale300_additional_v3_manifest.jsonl \
  --exclude-manifest mp/phase2/work/heuristic_completion_v3_manifest.jsonl \
  --exclude-manifest mp/phase2/work/nonheuristic_augmentation_v3_manifest.jsonl \
  --profiles mp/phase3/work/model_guided_smoke_profiles.jsonl \
  --manifest mp/phase3/work/model_guided_smoke_manifest.jsonl \
  --snapshots-dir mp/phase3/work/model_guided_smoke_snapshots

python3 mp/phase3/qc_model_guided.py \
  --manifest mp/phase3/work/model_guided_smoke_manifest.jsonl \
  --exclude-manifest mp/phase2/work/pilot_v3_manifest.jsonl \
  --exclude-manifest mp/phase2/work/scale300_additional_v3_manifest.jsonl \
  --exclude-manifest mp/phase2/work/heuristic_completion_v3_manifest.jsonl \
  --exclude-manifest mp/phase2/work/nonheuristic_augmentation_v3_manifest.jsonl \
  --output mp/phase3/work/model_guided_smoke_qc.md
```

The second command must report `QC status: PASS`.

### Build the full manifest

Use different output names from the smoke test:

```sh
python3 mp/phase3/collect_model_guided.py \
  --exclude-manifest mp/phase2/work/pilot_v3_manifest.jsonl \
  --exclude-manifest mp/phase2/work/scale300_additional_v3_manifest.jsonl \
  --exclude-manifest mp/phase2/work/heuristic_completion_v3_manifest.jsonl \
  --exclude-manifest mp/phase2/work/nonheuristic_augmentation_v3_manifest.jsonl \
  --profiles mp/phase3/work/model_guided_v1_profiles.jsonl \
  --manifest mp/phase3/work/model_guided_v1_manifest.jsonl \
  --snapshots-dir mp/phase3/work/model_guided_v1_snapshots
```

If collection is interrupted, rerun that command with `--resume`. Do not use
`--overwrite` after validation has begun. The default prediction batch size is
512; reduce it with `--prediction-batch-size 256` only if collection is short
of memory.

Audit the frozen selection before launching validation:

```sh
python3 mp/phase3/qc_model_guided.py \
  --manifest mp/phase3/work/model_guided_v1_manifest.jsonl \
  --exclude-manifest mp/phase2/work/pilot_v3_manifest.jsonl \
  --exclude-manifest mp/phase2/work/scale300_additional_v3_manifest.jsonl \
  --exclude-manifest mp/phase2/work/heuristic_completion_v3_manifest.jsonl \
  --exclude-manifest mp/phase2/work/nonheuristic_augmentation_v3_manifest.jsonl \
  --output mp/phase3/work/model_guided_v1_manifest_qc.md
```

### Measure the new intervals

Preview the exact commands first, run 20 measurements, then resume the same
result file without the limit:

```sh
python3 mp/phase2/run_segments.py \
  --manifest mp/phase3/work/model_guided_v1_manifest.jsonl \
  --output mp/phase3/work/model_guided_v1_temporal_results.jsonl \
  --jobs 8

python3 mp/phase2/run_segments.py \
  --manifest mp/phase3/work/model_guided_v1_manifest.jsonl \
  --output mp/phase3/work/model_guided_v1_temporal_results.jsonl \
  --timeout 600 --memory-gb 4 --jobs 8 --limit 20 --execute

python3 mp/phase2/run_segments.py \
  --manifest mp/phase3/work/model_guided_v1_manifest.jsonl \
  --output mp/phase3/work/model_guided_v1_temporal_results.jsonl \
  --timeout 600 --memory-gb 4 --jobs 8 --execute
```

The runner resumes by `run_id`, so the last command does not repeat the first
20 measurements.

### Final QC and analysis table

```sh
python3 mp/phase3/qc_model_guided.py \
  --manifest mp/phase3/work/model_guided_v1_manifest.jsonl \
  --exclude-manifest mp/phase2/work/pilot_v3_manifest.jsonl \
  --exclude-manifest mp/phase2/work/scale300_additional_v3_manifest.jsonl \
  --exclude-manifest mp/phase2/work/heuristic_completion_v3_manifest.jsonl \
  --exclude-manifest mp/phase2/work/nonheuristic_augmentation_v3_manifest.jsonl \
  --results mp/phase3/work/model_guided_v1_temporal_results.jsonl \
  --output mp/phase3/work/model_guided_v1_qc.md

python3 mp/phase2/merge_phase2.py \
  --manifest mp/phase3/work/model_guided_v1_manifest.jsonl \
  --results mp/phase3/work/model_guided_v1_temporal_results.jsonl \
  --output mp/phase3/work/model_guided_v1_dataset.csv
```

Keep this dataset as a separate provenance unit. It can be harmonized with the
four Phase 2 tables when the model is refit; the frozen pre-outcome predictions
in the profile records must be retained for an unbiased prospective evaluation.
End-to-end runtime claims still require an integrated multi-segment execution
that includes feature extraction, path selection, IR conversion, and process
overhead.
