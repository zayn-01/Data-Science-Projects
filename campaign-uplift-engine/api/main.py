import logging
from pathlib import Path
import sys
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, model_validator

app = FastAPI(
    title="Campaign Uplift Scoring API",
    description="Estimates Conditional Average Treatment Effects (CATE) for email campaigns.",
    version="1.0.0",
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.preprocessing import encode_features
from src.history_segments import history_segment_matches_value
from src.model_compat import econml_lightgbm_array_compat
from src.model_bundle import MODEL_BUNDLE_VERSION

BUNDLE_PATH = PROJECT_ROOT / "artifacts" / "uplift_bundle.joblib"
logger = logging.getLogger(__name__)
try:
    bundle = joblib.load(BUNDLE_PATH)
except FileNotFoundError:
    bundle = None
if bundle is not None and bundle.get("bundle_version") != MODEL_BUNDLE_VERSION:
    logger.error("Unsupported model bundle version at %s", BUNDLE_PATH)
    bundle = None


class CustomerFeatures(BaseModel):
    recency: int = Field(..., ge=1, le=12, examples=[4])
    history_segment: Literal[
        "1) $0 - $100",
        "2) $100 - $200",
        "3) $200 - $350",
        "4) $350 - $500",
        "5) $500 - $750",
        "6) $750 - $1,000",
        "7) $1,000 +",
    ] = Field(..., examples=["3) $200 - $350"])
    history: float = Field(..., ge=0, examples=[245.50])
    mens: int = Field(..., ge=0, le=1, examples=[1])
    womens: int = Field(..., ge=0, le=1, examples=[0])
    zip_code: Literal["Urban", "Surburban", "Rural"] = Field(..., examples=["Surburban"])
    newbie: int = Field(..., ge=0, le=1, examples=[0])
    channel: Literal["Web", "Phone", "Multichannel"] = Field(..., examples=["Web"])

    @model_validator(mode="after")
    def validate_history_segment(self) -> "CustomerFeatures":
        if not history_segment_matches_value(self.history, self.history_segment):
            raise ValueError("history_segment must match the history spend band.")
        return self


@app.get("/health")
def health_check():
    if bundle is None:
        return {"status": "not_ready", "models_loaded": []}
    models_loaded = sorted(
        {
            model_name
            for arm_models in bundle["models"].values()
            for model_name in arm_models
        }
    )
    return {
        "status": "ok",
        "campaign_arms": list(bundle["campaign_arms"]),
        "models_loaded": models_loaded,
    }


@app.post("/predict_uplift")
def predict_uplift(
    customer: CustomerFeatures,
    campaign_arm: Literal["mens_email", "womens_email"] = "mens_email",
    model_type: Literal["s_learner", "t_learner", "x_learner"] | None = None,
    email_cost: float = Query(default=0.10, ge=0.0, le=5.0),
    visit_value: float = Query(default=8.50, gt=0.0, le=100.0),
):
    if bundle is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifacts are not available. Run python -m src.train first.",
        )
    selected_model = model_type or (
        "s_learner" if campaign_arm == "mens_email" else "t_learner"
    )
    try:
        raw_df = pd.DataFrame([customer.model_dump()])
        encoded, _, _ = encode_features(
            raw_df,
            feature_columns=bundle["feature_columns"],
            column_mapping=bundle["column_mapping"],
        )

        model = bundle["models"][campaign_arm][selected_model]
        if selected_model == "x_learner":
            with econml_lightgbm_array_compat():
                uplift = float(model.effect(encoded)[0])
        elif selected_model == "s_learner":
            uplift = float(
                model.predict_proba(encoded.assign(treatment=1))[:, 1][0]
                - model.predict_proba(encoded.assign(treatment=0))[:, 1][0]
            )
        else:
            m0 = model["m0"]
            m1 = model["m1"]
            uplift = float(
                m1.predict_proba(encoded)[:, 1][0]
                - m0.predict_proba(encoded)[:, 1][0]
            )

        break_even_uplift = email_cost / visit_value
        expected_net_value = uplift * visit_value - email_cost
        return {
            "campaign_arm": campaign_arm,
            "model_used": selected_model,
            "predicted_uplift": round(uplift, 5),
            "predicted_uplift_pct": f"{uplift * 100:+.2f}%",
            "break_even_uplift": round(break_even_uplift, 5),
            "estimated_net_value_per_contact": round(expected_net_value, 2),
            "economic_assessment": "point_estimate_only",
            "decision_caveat": (
                "This is not a send/suppress decision. Individual treatment-effect uncertainty "
                "is not estimated; validate any targeting policy in a randomized campaign."
            ),
        }
    except Exception as exc:
        logger.exception(
            "Uplift prediction failed for %s using %s",
            campaign_arm,
            selected_model,
        )
        raise HTTPException(status_code=500, detail="Uplift prediction failed.") from exc