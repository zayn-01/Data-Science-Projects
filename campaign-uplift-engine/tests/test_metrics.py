import unittest

import numpy as np

from src.metrics import (
    bootstrap_uplift_intervals,
    compute_decile_table,
    compute_uplift_metrics,
)


class UpliftMetricsTests(unittest.TestCase):
    def test_metrics_include_zero_target_point_and_stay_finite_without_net_lift(self):
        y = np.array([0, 0, 1, 1] * 25)
        treatment = np.array([0, 1, 0, 1] * 25)
        scores = np.zeros(len(y))

        result = compute_uplift_metrics(y, scores, treatment)

        self.assertEqual(len(result["qini_curve"]), len(y) + 1)
        self.assertEqual(result["qini_curve"][0], 0.0)
        self.assertTrue(np.isfinite(result["qini_auc"]))
        self.assertTrue(np.isfinite(result["auuc"]))
        self.assertTrue(np.isfinite(result["uplift_at_30"]))

    def test_decile_one_contains_highest_predicted_scores(self):
        y = np.array([0, 1] * 50)
        treatment = np.array([0, 1] * 50)
        scores = np.arange(len(y), dtype=float)

        table = compute_decile_table(y, scores, treatment)

        self.assertEqual(table.iloc[0]["decile"], "D1")
        self.assertGreater(
            table.iloc[0]["pred_uplift"],
            table.iloc[-1]["pred_uplift"],
        )
        self.assertTrue(table["actual_uplift"].notna().all())

    def test_rejects_unpaired_or_malformed_inputs(self):
        with self.assertRaisesRegex(ValueError, "Both treatment and control"):
            compute_uplift_metrics(
                np.array([0, 1]),
                np.array([0.1, 0.2]),
                np.array([1, 1]),
            )
        with self.assertRaisesRegex(ValueError, "equal, non-zero lengths"):
            compute_uplift_metrics(
                np.array([0, 1]),
                np.array([0.1]),
                np.array([0, 1]),
            )
        with self.assertRaisesRegex(ValueError, "Treatment must be binary"):
            compute_uplift_metrics(
                np.array([0, 1]),
                np.array([0.1, 0.2]),
                np.array([0, 1.2]),
            )

    def test_qini_metrics_work_below_ten_rows_but_deciles_require_ten(self):
        y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        treatment = np.array([0, 1, 1, 0, 0, 1, 0, 1])
        scores = np.linspace(0.1, 0.8, len(y))

        result = compute_uplift_metrics(y, scores, treatment)

        self.assertTrue(np.isfinite(result["qini_auc"]))
        with self.assertRaisesRegex(ValueError, "At least 10 rows"):
            compute_decile_table(y, scores, treatment)

    def test_bootstrap_returns_group_resampled_intervals(self):
        y = np.array([0, 1] * 50)
        treatment = np.array([0, 1] * 50)
        scores = np.linspace(-1, 1, len(y))
        groups = np.repeat(np.arange(25), 4)

        intervals = bootstrap_uplift_intervals(
            y,
            scores,
            treatment,
            groups,
            n_bootstrap=20,
            random_state=7,
        )

        self.assertEqual(intervals["bootstrap_replicates"], 20)
        self.assertEqual(len(intervals["policy_intervals"]), 20)
        first_policy_interval = intervals["policy_intervals"][0]
        self.assertIn("incremental_visits_vs_random_ci_low", first_policy_interval)
        self.assertIn("incremental_visits_vs_random_ci_high", first_policy_interval)
        self.assertLessEqual(intervals["qini_auc_ci_low"], intervals["qini_auc_ci_high"])
        self.assertLessEqual(
            intervals["uplift_at_30_ci_low"], intervals["uplift_at_30_ci_high"]
        )

    def test_profile_bootstrap_detects_ranked_policy_gain_over_random(self):
        treatment = np.tile([0, 1], 100)
        high_uplift_group = np.repeat(np.r_[np.ones(50), np.zeros(50)], 2)
        outcomes = (treatment * high_uplift_group).astype(int)
        scores = high_uplift_group.astype(float)
        groups = np.repeat(np.arange(100), 2)

        intervals = bootstrap_uplift_intervals(
            outcomes,
            scores,
            treatment,
            groups,
            n_bootstrap=200,
            random_state=11,
        )
        top_half = next(
            row for row in intervals["policy_intervals"]
            if row["target_fraction"] == 0.5
        )

        self.assertGreater(top_half["incremental_visits_vs_random_ci_low"], 0)


if __name__ == "__main__":
    unittest.main()
