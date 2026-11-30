# Standalone learned cut-point heuristic: existing-data evaluation

## Evaluation scope

This evaluation contains **6,275 measured segments** from
**300 functions**. Every prediction and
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

| Model | Harrell C-index | Timeout Brier | Bad-verdict AUROC |
| --- | --- | --- | --- |
| `learned_modified_count` | 0.773 | 0.136 | 0.539 |
| `learned_boundary` | 0.834 | 0.111 | 0.788 |

Harrell's C-index measures completion-time ranking under censoring. Timeout
Brier score measures probability accuracy at 600 seconds (lower is better).
Bad-verdict AUROC covers unsupported, verification-failure, and incorrect
outcomes.

## Observed policy outcomes

| Method | Complete | Any timeout | Any bad | Mean segments | Mean capped s | Median capped s | Geo. speedup vs Dynamic | Geo. speedup vs E2E |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `end_to_end` | 51.0% | 45.3% | 3.7% | 1.00 | 292.90 | 196.8 | 1.517× | 1.000× |
| `mean` | 50.7% | 44.7% | 8.7% | 3.64 | 803.38 | 134.1 | 1.099× | 0.725× |
| `median` | 51.0% | 45.0% | 8.0% | 4.18 | 909.20 | 134.1 | 1.021× | 0.673× |
| `top2` | 51.0% | 44.0% | 8.7% | 4.54 | 788.16 | 141.3 | 1.089× | 0.718× |
| `fixed` | 49.0% | 47.0% | 9.0% | 4.00 | 530.98 | 255.5 | 1.036× | 0.683× |
| `dynamic_four` | 51.7% | 44.3% | 7.7% | 3.14 | 724.68 | 131.4 | 1.103× | 0.727× |
| `dynamic` | 51.0% | 44.7% | 8.0% | 4.00 | 1008.63 | 143.6 | 1.000× | 0.659× |
| `learned_modified_count` | 51.0% | 45.3% | 3.7% | 1.00 | 292.90 | 196.8 | 1.517× | 1.000× |
| `learned_boundary` | 52.0% | 44.7% | 7.0% | 3.65 | 417.05 | 127.8 | 1.452× | 0.957× |

All policy totals use the actual saved outcome for every selected edge. A
timeout contributes 600 seconds. `summed_wall_seconds` and per-function paths
are available in the CSV outputs.

## Main findings

- The boundary model achieved **1.452×** geometric-mean capped-time speedup relative to Dynamic, with **52.0%** complete paths.
- The modified-count-only optimizer achieved **1.517×** speedup and **51.0%** complete paths. It selected an end-to-end-equivalent path for every function.
- Against undecomposed end-to-end validation, the boundary policy's geometric-mean speedup was **0.957×** and its complete-path rate changed by **+1.0 percentage points**. Thus, the extra features improve prediction, but this restricted policy does not yet establish an overall runtime improvement over no decomposition.
- The boundary selector formed **15** paths not identical to any single baseline heuristic.
- The boundary policy selected augmentation-only edges in **0** function-path positions; the remainder came from the measured DESTIVA heuristic union/end-to-end pool.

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
