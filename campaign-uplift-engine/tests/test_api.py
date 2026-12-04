import unittest
import warnings

from fastapi.testclient import TestClient

from api.main import app
from src.model_bundle import MODEL_BUNDLE_VERSION
import api.main as api_module


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    @staticmethod
    def valid_customer():
        return {
            "recency": 4,
            "history_segment": "3) $200 - $350",
            "history": 245.5,
            "mens": 1,
            "womens": 0,
            "zip_code": "Surburban",
            "newbie": 0,
            "channel": "Web",
        }

    def test_rejects_inconsistent_history_and_segment(self):
        customer = self.valid_customer()
        customer["history_segment"] = "1) $0 - $100"

        response = self.client.post("/predict_uplift", json=customer)

        self.assertEqual(response.status_code, 422)
        self.assertIn("history_segment must match", response.text)

    def test_valid_customer_receives_caveated_point_estimate(self):
        response = self.client.post("/predict_uplift", json=self.valid_customer())

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["model_used"], "s_learner")
        self.assertEqual(response.json()["economic_assessment"], "point_estimate_only")
        self.assertIn("decision_caveat", response.json())

    def test_scoring_bundle_uses_current_version(self):
        self.assertEqual(api_module.bundle["bundle_version"], MODEL_BUNDLE_VERSION)

    def test_health_reports_every_loaded_model(self):
        # Regression test: /health used to hardcode ["x_learner", "t_learner"],
        # silently omitting s_learner even though it is loaded and is the
        # default model for the mens_email arm.
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(
            set(body["models_loaded"]), {"s_learner", "t_learner", "x_learner"}
        )
        self.assertEqual(
            set(body["campaign_arms"]), {"mens_email", "womens_email"}
        )

    def test_default_model_for_womens_arm_remains_t_learner(self):
        response = self.client.post(
            "/predict_uplift?campaign_arm=womens_email",
            json=self.valid_customer(),
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["model_used"], "t_learner")

    def test_x_learner_scoring_suppresses_only_internal_feature_name_warning(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            response = self.client.post(
                "/predict_uplift?model_type=x_learner",
                json=self.valid_customer(),
            )

        self.assertEqual(response.status_code, 200)
        self.assertFalse(
            any("does not have valid feature names" in str(w.message) for w in caught)
        )


if __name__ == "__main__":
    unittest.main()