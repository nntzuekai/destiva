# DESTIVA Phase 2: segment-level statistical analysis

## Scope

The analysis contains **6,275 unique segment measurements** from **300 functions**. Of these, **3,554** have a nonzero modified-instruction total. It uses saved schema-v3 results and does not rerun LLVM, Alive2, or Z3.

Timeouts are right-censored at **600 seconds**. Correct, syntactic-skip, unsupported, and verification-failure runs have observed internal verification times; verdict composition is reported separately.

## Data audit

| Cohort | Segments | Active | Timeout | Syntactic skip | Completed median (s) |
| --- | --- | --- | --- | --- | --- |
| destiva_heuristic_union | 4221 | 2954 | 29.3% | 18.7% | 0.1379 |
| end_to_end_only | 254 | 254 | 53.1% | 0.0% | 0.8007 |
| nonheuristic_augmentation | 1800 | 346 | 9.1% | 68.8% | 0.0006587 |

| Verdict | Segments |
| --- | --- |
| correct | 2514 |
| syntactic_skip | 2030 |
| timeout | 1535 |
| unsupported | 113 |
| verification_failure | 83 |

The primary inferential and predictive subset is the active-segment population. The all-segment outputs are retained because zero-change intervals are a real outcome of cut-point selection, but their many syntactic skips otherwise dominate the analysis.

## Strongest timeout-aware active-segment associations

Hazard ratios below one indicate slower completion or greater timeout risk. Each model adjusts for modified-instruction total, segment span, pipeline position, input-function size, benchmark, and sampling cohort where those variables are not the tested feature. Confidence intervals and p-values use function-clustered sandwich uncertainty; BH q-values correct the active-segment feature family.

| Feature | Family | Transform | HR/SD | Clustered 95% CI | BH q |
| --- | --- | --- | --- | --- | --- |
| `start_ir_instruction_count` | boundary_cfg_dependency | log1p | 0.272 | [0.173, 0.429] | 2.42e-07 |
| `segment_unmodified_pass_count` | interval_distribution | log1p | 0.362 | [0.213, 0.615] | 0.0008 |
| `start_dependency_edge_count` | boundary_cfg_dependency | log1p | 0.369 | [0.261, 0.523] | 2.42e-07 |
| `start_category_memory_count` | boundary_cfg_dependency | log1p | 0.497 | [0.385, 0.641] | 5.46e-07 |
| `segment_diff_total` | modified_count_baseline | log1p | 0.558 | [0.490, 0.635] | 4.68e-17 |
| `cumulative_touched_post_integer_type_mentions` | operands_types | log1p | 1.546 | [1.194, 2.002] | 0.00419 |
| `start_cyclomatic_complexity` | boundary_cfg_dependency | log1p | 0.689 | [0.550, 0.862] | 0.0046 |
| `abs_delta_ir_instruction_count` | boundary_cfg_dependency | log1p | 0.702 | [0.623, 0.792] | 1.84e-07 |
| `abs_delta_dependency_edge_count` | boundary_cfg_dependency | log1p | 0.710 | [0.629, 0.801] | 2.5e-07 |
| `start_basic_block_count` | boundary_cfg_dependency | log1p | 0.724 | [0.582, 0.900] | 0.0104 |
| `cumulative_touched_post_pointer_type_mentions` | operands_types | log1p | 0.737 | [0.612, 0.889] | 0.00511 |
| `segment_end_position` | interval_distribution | raw | 1.354 | [1.212, 1.514] | 6.02e-07 |
| `start_inst_call_count` | boundary_cfg_dependency | log1p | 0.739 | [0.577, 0.946] | 0.037 |
| `start_cfg_edge_count` | boundary_cfg_dependency | log1p | 0.749 | [0.604, 0.930] | 0.0226 |
| `net_touched_post_pointer_type_mentions` | net_changes | log1p | 0.774 | [0.644, 0.931] | 0.0177 |

### Verdict sensitivity

Excluding unsupported and verification-failure records does not materially alter the active-segment associations: **48/48** coefficient directions agree, coefficient correlation is **0.996**, and **21** features pass BH q < 0.05 in both analyses.

## Function-grouped predictive comparison

Five-fold analytical resampling keeps every segment from a function in the same fold. These folds are generated for evaluation only and are not permanent train/test assignments. Harrell's C-index is censoring-aware; 0.5 is chance ranking and larger is better.

| Model | Mean C-index | Fold SD | Δ vs context |
| --- | --- | --- | --- |
| `all_without_instruction_categories` | 0.816 | 0.023 | +0.059 |
| `all_without_net_changes` | 0.816 | 0.024 | +0.059 |
| `all_without_interval_distribution` | 0.815 | 0.023 | +0.057 |
| `all_characteristics` | 0.815 | 0.022 | +0.057 |
| `all_without_operands_types` | 0.814 | 0.020 | +0.057 |
| `context_plus_boundary_cfg_dependency` | 0.813 | 0.022 | +0.056 |
| `all_without_boundary_cfg_dependency` | 0.794 | 0.012 | +0.037 |
| `context_plus_operands_types` | 0.791 | 0.015 | +0.033 |
| `context_plus_net_changes` | 0.788 | 0.009 | +0.030 |
| `context_plus_instruction_categories` | 0.777 | 0.014 | +0.019 |
| `modified_count_plus_context` | 0.758 | 0.010 | +0.000 |
| `context_plus_interval_distribution` | 0.752 | 0.010 | -0.005 |
| `modified_count_only` | 0.699 | 0.013 | -0.059 |

## Generated plots

- [cohort_outcome_rates.png](plots/cohort_outcome_rates.png)
- [active_segment_cox_associations.png](plots/active_segment_cox_associations.png)
- [active_segment_model_comparison.png](plots/active_segment_model_comparison.png)

## Interpretation constraints

1. Associations are observational and do not show that changing one characteristic will change solver time.
2. Heuristic and non-heuristic cohorts were sampled differently. Cohort adjustment reduces but cannot eliminate selection effects.
3. Overlapping intervals from one function are dependent; clustered uncertainty and grouped resampling address this at the function level.
4. The proportional-hazards model summarizes completion ordering. A hazard ratio is not a direct multiplicative runtime effect.
5. `sampling_diff_tertile` is relative to a function/stratum and is not a substitute for the actual modified-instruction total.
6. Features used here are static pre-validation characteristics. Solver-internal diagnostics are intentionally excluded from heuristic models.

## Machine-readable outputs

- `combined_dataset.csv`: harmonized rows with cohort, censoring, and active-segment labels.
- `group_summaries.csv`: verdict and timing summaries with function-clustered rate intervals.
- `cox_feature_associations.csv`: adjusted timeout-aware feature associations.
- `cv_fold_results.csv`: per-fold grouped predictive results.
- `cv_model_summary.csv`: cross-validation and feature-family comparison summary.
- `analysis.metadata.json`: inputs, counts, methods, and configuration.
