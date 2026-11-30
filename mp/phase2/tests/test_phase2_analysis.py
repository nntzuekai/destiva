#!/usr/bin/env python3
"""Tests for the Phase 2 statistical analysis helpers."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
PHASE2 = ROOT / "mp" / "phase2"
sys.path.insert(0, str(PHASE2))

from analyze_phase2 import (
    cluster_robust_covariance,
    cohort_for,
    cox_fit,
    grouped_folds,
    harrell_c_index,
)


class AnalysisTests(unittest.TestCase):
    def test_cohort_labels_distinguish_baselines_and_augmentation(self) -> None:
        self.assertEqual(
            cohort_for({"selected_by": "mean;end_to_end"}),
            "destiva_heuristic_union",
        )
        self.assertEqual(
            cohort_for({"selected_by": "end_to_end"}),
            "end_to_end_only",
        )
        self.assertEqual(
            cohort_for({"selected_by": "nonheuristic_augmentation"}),
            "nonheuristic_augmentation",
        )

    def test_harrell_c_index_respects_censoring_and_risk_order(self) -> None:
        times = np.asarray([1.0, 2.0, 3.0, 4.0])
        events = np.asarray([True, True, False, True])
        risk = np.asarray([4.0, 3.0, 2.0, 1.0])
        self.assertEqual(harrell_c_index(times, events, risk), 1.0)
        self.assertEqual(harrell_c_index(times, events, -risk), 0.0)

    def test_grouped_folds_never_split_a_function(self) -> None:
        rows = []
        for benchmark in ("a", "b"):
            for function in range(7):
                for _ in range(3):
                    rows.append({
                        "benchmark": benchmark,
                        "relative_ir": f"{benchmark}/f{function}.ll",
                    })
        assignment = grouped_folds(rows, 5, 9)
        self.assertEqual(len(assignment), 14)
        self.assertEqual(set(assignment.values()), set(range(5)))
        for function in assignment:
            observed = {
                assignment[row["relative_ir"]]
                for row in rows if row["relative_ir"] == function
            }
            self.assertEqual(len(observed), 1)

    def test_clustered_cox_fit_returns_finite_uncertainty(self) -> None:
        x = np.linspace(-2, 2, 60)
        design = x[:, None]
        times = np.exp(-x) + 0.01
        events = np.ones(60, dtype=bool)
        events[::7] = False
        times[~events] = 4.0
        clusters = np.asarray([f"f{index // 3}" for index in range(60)], dtype=object)
        beta, information, converged = cox_fit(times, events, design)
        covariance = cluster_robust_covariance(
            times, events, design, beta, information, clusters,
        )
        self.assertTrue(converged)
        self.assertGreater(beta[0], 0)
        self.assertTrue(np.all(np.isfinite(covariance)))
        self.assertGreaterEqual(covariance[0, 0], 0)


if __name__ == "__main__":
    unittest.main()
