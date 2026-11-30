# Phase 3: learned temporal cut-point heuristic

Phase 3 turns the Phase 2 segment-level findings into a standalone temporal
decomposition policy. It consumes the harmonized Phase 2 dataset, learns a
timeout-aware segment cost model, and chooses a complete sequence of validation
segments for each optimization pipeline.

It does not change DESTIVA or invoke LLVM, Alive2, or Z3. The current
implementation is an offline, candidate-restricted evaluation: it can choose
and recombine collected segments, but it cannot select an interval whose
features and outcome were not collected in Phase 2.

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

## Limitation and prospective evaluation

The existing dataset contains only selected candidate intervals rather than
all possible pass pairs. A deployment evaluation must generate cheap features
for every candidate interval, freeze cross-fitted paths before observing their
outcomes, measure newly selected edges, and perform one integrated invocation
per function and method. That experiment is also needed to include feature
extraction, path selection, IR conversion, and multi-segment process overhead.
