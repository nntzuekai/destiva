#!/usr/bin/env python3
"""Tests for the standalone learned cut-point policy."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
PHASE3 = ROOT / "mp" / "phase3"
sys.path.insert(0, str(PHASE3))

from cutpoint_heuristic import (
    NumericTransformer,
    SegmentModel,
    baseline_hazard,
    baseline_path,
    choose_learned_path,
    grouped_folds,
    logistic_fit,
    pareto_paths,
)
from collect_model_guided import (
    select_path_connected_cohort,
    shortest_path,
)


def edge(start: int, end: int, labels: str = "", function: str = "b/f.ll") -> dict[str, str]:
    return {
        "segment_id": f"{function}:{start}:{end}",
        "relative_ir": function,
        "benchmark": function.split("/", 1)[0],
        "start_index": str(start),
        "end_index": str(end),
        "selected_by": labels,
    }


class CutpointHeuristicTests(unittest.TestCase):
    def test_transformer_uses_training_statistics_only(self) -> None:
        rows = [
            {"x": "0", "constant": "1"},
            {"x": "2", "constant": "1"},
            {"x": "100", "constant": "9"},
        ]
        transformer = NumericTransformer.fit(rows, np.asarray([0, 1]), ("x", "constant"))
        self.assertEqual(transformer.names, ("x",))
        transformed = transformer.transform(rows, np.asarray([0, 1, 2]))
        np.testing.assert_allclose(transformed[:2, 0], [-1, 1])
        self.assertGreater(transformed[2, 0], 50)

    def test_baseline_hazard_has_one_increment_per_event_time(self) -> None:
        times = np.asarray([1.0, 2.0, 2.0, 4.0])
        events = np.asarray([True, True, False, True])
        event_times, increments = baseline_hazard(times, events, np.zeros(4))
        np.testing.assert_allclose(event_times, [1.0, 2.0, 4.0])
        np.testing.assert_allclose(increments, [0.25, 1 / 3, 1.0])

    def test_logistic_fit_separates_simple_labels(self) -> None:
        design = np.asarray([[-2.0], [-1.0], [1.0], [2.0]])
        labels = np.asarray([0.0, 0.0, 1.0, 1.0])
        beta, converged = logistic_fit(design, labels)
        self.assertTrue(converged)
        self.assertGreater(beta[1], 0)

    def test_baseline_path_requires_contiguous_unique_edges(self) -> None:
        rows = [edge(0, 2, "mean"), edge(2, 5, "mean"), edge(0, 5, "end_to_end")]
        self.assertEqual(baseline_path(rows, range(3), "mean", 5), (0, 1))
        self.assertEqual(baseline_path(rows, range(3), "end_to_end", 5), (2,))

    def test_pareto_path_discards_dominated_alternative(self) -> None:
        rows = [edge(0, 1), edge(1, 3), edge(0, 2), edge(2, 3), edge(0, 3)]
        costs = {0: 1.0, 1: 1.0, 2: 3.0, 3: 3.0, 4: 5.0}
        risks = {0: 0.3, 1: 0.3, 2: 0.05, 3: 0.05, 4: 1.0}
        frontier = pareto_paths(rows, range(5), costs, risks, 3)
        observed = {(label.cost, label.risk, label.edges) for label in frontier}
        self.assertEqual(observed, {(2.0, 0.6, (0, 1)), (6.0, 0.1, (2, 3))})

    def test_reliability_constraint_selects_fastest_feasible_path(self) -> None:
        rows = [edge(0, 1), edge(1, 3), edge(0, 2), edge(2, 3), edge(0, 3)]
        costs = {0: 1.0, 1: 1.0, 2: 3.0, 3: 3.0, 4: 5.0}
        risks = {0: 0.3, 1: 0.3, 2: 0.05, 3: 0.05, 4: 1.0}
        path, cost, risk, budget = choose_learned_path(
            rows, range(5), costs, risks, 3, [(2, 3), (4,)],
        )
        self.assertEqual(path, (2, 3))
        self.assertEqual(cost, 6.0)
        self.assertAlmostEqual(risk, 0.1)
        self.assertAlmostEqual(budget, 0.1)

    def test_grouped_folds_keep_functions_together(self) -> None:
        rows = []
        for benchmark in ("a", "b"):
            for number in range(6):
                rows.extend([
                    {"benchmark": benchmark, "relative_ir": f"{benchmark}/f{number}.ll"},
                    {"benchmark": benchmark, "relative_ir": f"{benchmark}/f{number}.ll"},
                ])
        assignments = grouped_folds(rows, 3, 7)
        self.assertEqual(set(assignments.values()), {0, 1, 2})
        self.assertEqual(len(assignments), 12)

    def test_saved_model_round_trip_preserves_predictions(self) -> None:
        transformer = NumericTransformer(
            requested_names=("x",), names=("x",), log_flags=(False,),
            means=np.asarray([2.0]), standard_deviations=np.asarray([1.5]),
        )
        model = SegmentModel(
            transformer=transformer,
            cox_beta=np.asarray([0.4]),
            event_times=np.asarray([1.0, 3.0]),
            hazard_increments=np.asarray([0.2, 0.5]),
            bad_beta=np.asarray([-2.0, 0.25]),
            overhead_seconds=0.01,
            cox_converged=True,
            logistic_converged=True,
        )
        restored = SegmentModel.from_metadata(model.metadata())
        rows = [{"x": "1"}, {"x": "4"}]
        expected = model.predict(rows, np.asarray([0, 1]))
        actual = restored.predict(rows, np.asarray([0, 1]))
        for name in expected:
            np.testing.assert_allclose(actual[name], expected[name])

    def test_bounded_shortest_path_respects_segment_cap(self) -> None:
        weights = {
            (0, 1): 1.0, (0, 2): 10.0,
            (1, 2): 1.0,
        }
        self.assertEqual(shortest_path(3, weights, 1), ((0, 2),))
        self.assertEqual(shortest_path(3, weights, 2), ((0, 1), (1, 2)))

    def test_model_guided_cohort_emits_only_missing_complete_path_edges(self) -> None:
        predictions = {}
        for start in range(4):
            for end in range(start + 1, 5):
                predictions[start, end] = {
                    "rmst_seconds": float(end - start),
                    "timeout_probability": 0.1,
                    "bad_probability": 0.02,
                    "success_probability": 0.882,
                    "cost_seconds": float(end - start),
                    "risk": 0.12,
                }
        selected, memberships, plans = select_path_connected_cohort(
            "b/f.ll", 5, predictions, {(0, 4)},
            max_new_segments=6, max_path_segments=3, seed=11,
        )
        self.assertTrue(selected)
        self.assertNotIn((0, 4), selected)
        self.assertLessEqual(len(selected), 6)
        self.assertEqual(set(selected), set(memberships))
        for plan in plans:
            current = 0
            for planned_edge in plan["edges"]:
                self.assertEqual(planned_edge["start_index"], current)
                current = planned_edge["end_index"]
            self.assertEqual(current, 4)


if __name__ == "__main__":
    unittest.main()
