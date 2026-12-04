from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest


class DashboardTests(unittest.TestCase):
    def test_dashboard_renders_without_exceptions(self):
        dashboard_path = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"
        app = AppTest.from_file(str(dashboard_path)).run(timeout=60)

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(
            app.title[0].value,
            "Campaign Uplift & Incremental Targeting Dashboard",
        )
        self.assertEqual(app.radio[0].value, "S-Learner")

    def test_womens_arm_defaults_to_t_learner(self):
        dashboard_path = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"
        app = AppTest.from_file(str(dashboard_path)).run(timeout=60)
        arm_selector = next(
            widget
            for widget in app.selectbox
            if widget.label == "Campaign arm vs. no email"
        )
        arm_selector.select("womens_email")

        app.run(timeout=60)

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.radio[0].value, "T-Learner")

    def test_mens_s_learner_customer_score_renders(self):
        dashboard_path = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"
        app = AppTest.from_file(str(dashboard_path)).run(timeout=60)
        next(
            widget
            for widget in app.button
            if widget.label == "Estimate Individual Uplift"
        ).click()

        app.run(timeout=60)

        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("S-Learner" in item.value for item in app.success))

    def test_each_meta_learner_shows_its_own_qini_auc(self):
        # Regression test: the dashboard previously scored every non-X-Learner
        # selection with the T-Learner's uplift column, so S-Learner and
        # T-Learner silently showed identical charts and metrics for the same
        # campaign arm. This asserts the three models now report distinct
        # holdout Qini-AUC values for the same arm.
        dashboard_path = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"
        app = AppTest.from_file(str(dashboard_path)).run(timeout=60)

        qini_auc_by_model = {}
        for label in ("S-Learner", "T-Learner", "X-Learner"):
            app.radio[0].set_value(label).run(timeout=60)
            self.assertEqual(len(app.exception), 0)
            qini_auc_by_model[label] = app.metric[0].value

        self.assertEqual(len(set(qini_auc_by_model.values())), 3)


if __name__ == "__main__":
    unittest.main()
