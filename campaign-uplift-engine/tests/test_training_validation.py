import unittest
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from src.train import (
    _fit_pair_models,
    _grouped_holdout_indices,
    _predict_pair_models,
    _profile_group_ids,
    validate_training_data,
)


def valid_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "recency": [1, 2, 3],
            "history_segment": ["1) $0 - $100"] * 3,
            "history": [50.0, 60.0, 70.0],
            "mens": [0, 1, 0],
            "womens": [1, 0, 1],
            "zip_code": ["Urban"] * 3,
            "newbie": [0, 1, 0],
            "channel": ["Web"] * 3,
            "segment": ["No E-Mail", "Mens E-Mail", "Womens E-Mail"],
            "visit": [0, 1, 0],
        }
    )


class TrainingDataValidationTests(unittest.TestCase):
    def test_reports_duplicate_rows_without_dropping_them(self):
        frame = pd.concat([valid_frame(), valid_frame().iloc[[0]]], ignore_index=True)

        report = validate_training_data(frame)

        self.assertEqual(report["rows"], 4)
        self.assertEqual(report["exact_duplicate_rows"], 1)

    def test_rejects_invalid_outcome_values(self):
        frame = valid_frame()
        frame.loc[0, "visit"] = 2

        with self.assertRaisesRegex(ValueError, "visit outcome"):
            validate_training_data(frame)

    def test_rejects_out_of_range_recency(self):
        frame = valid_frame()
        frame.loc[0, "recency"] = 13

        with self.assertRaisesRegex(ValueError, "recency must be between"):
            validate_training_data(frame)

    def test_rejects_history_outside_its_declared_segment(self):
        frame = valid_frame()
        frame.loc[0, "history"] = 150.0

        with self.assertRaisesRegex(ValueError, "history_segment must match"):
            validate_training_data(frame)

    def test_grouped_holdout_keeps_identical_profiles_together(self):
        rows = []
        assignments = ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]
        for profile in range(10):
            for assignment in assignments:
                row = valid_frame().iloc[0].to_dict()
                row["recency"] = profile + 1
                row["history"] = 50.0 + profile
                row["segment"] = assignment
                row["visit"] = int(assignment == "Mens E-Mail")
                rows.append(row)
        frame = pd.DataFrame(rows)

        development, holdout = _grouped_holdout_indices(frame)
        groups = _profile_group_ids(frame)

        self.assertFalse(set(groups[development]) & set(groups[holdout]))
        self.assertEqual(len(development) + len(holdout), len(frame))

    def test_x_learner_uses_conditional_means_and_preserves_columns_without_warnings(self):
        features = pd.DataFrame(
            {
                "feature_0": np.linspace(0.0, 1.0, 100),
                "feature_1": np.tile([0, 1], 50),
            }
        )
        outcomes = np.tile([0, 1], 50)
        treatment = np.repeat([0, 1], 50)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            models = _fit_pair_models(features, outcomes, treatment)
            predictions = _predict_pair_models(models, features)

        self.assertEqual(
            set(predictions), {"t_learner", "x_learner", "s_learner"}
        )
        x_learner = models["x_learner"]
        self.assertTrue(all(isinstance(model, LGBMRegressor) for model in x_learner.models))
        for outcome_model in x_learner.models:
            mean_predictions = outcome_model.predict(features)
            self.assertTrue(np.all((mean_predictions >= 0) & (mean_predictions <= 1)))
            self.assertTrue(np.any(~np.isin(mean_predictions, [0, 1])))
        self.assertTrue(np.isfinite(predictions["s_learner"]).all())
        self.assertIn("treatment", models["s_learner"].feature_name_)
        self.assertFalse(
            any("does not have valid feature names" in str(w.message) for w in caught)
        )


if __name__ == "__main__":
    unittest.main()
