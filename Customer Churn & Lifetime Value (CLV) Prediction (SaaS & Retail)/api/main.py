import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi import Request
from pydantic import BaseModel, ConfigDict, Field, model_validator
import pandas as pd
from src.data_pipeline import load_real_retail_data, transform_to_rfm
from src.models.clv_bgnbd import RetailCLVPipeline


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if getattr(app.state, 'pipeline', None) is None:
        raw_data = load_real_retail_data("online_retail_II.csv")
        rfm_data = transform_to_rfm(raw_data)
        pipeline = RetailCLVPipeline()
        pipeline.fit(rfm_data)
        app.state.pipeline = pipeline
    yield


app = FastAPI(
    title="Churn & CLV Prediction API",
    description=(
        "API serving latent activity, next-window no-purchase risk, and expected "
        "CLV. All monetary inputs and outputs are in British pounds (GBP)."
    ),
    version="2.0.0",
    lifespan=lifespan
)

class CustomerPayload(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    customer_id: int
    frequency: int = Field(ge=0)
    recency: float = Field(ge=0)
    T: float = Field(gt=0)
    monetary_value: float = Field(ge=0)

    @model_validator(mode='after')
    def validate_rfm(self):
        if self.recency > self.T:
            raise ValueError("recency cannot exceed T")
        if (self.frequency == 0) != (self.recency == 0):
            raise ValueError(
                "frequency must be zero if and only if recency is zero"
            )
        if self.frequency > self.recency:
            raise ValueError(
                "frequency cannot exceed recency: purchases are counted once per day"
            )
        if self.frequency > 0 and self.monetary_value == 0:
            raise ValueError("monetary_value must be positive for repeat customers")
        return self

@app.get("/")
def health_check():
    return {"status": "healthy", "service": "ChurnPulse-CLV Inference Engine"}

@app.post("/predict")
def predict_customer_metrics(payload: CustomerPayload, request: Request):
    pipeline = getattr(request.app.state, 'pipeline', None)
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Prediction model is not initialized")

    df_input = pd.DataFrame([payload.model_dump()])
    try:
        results = pipeline.predict(df_input, time_horizon_days=90)
        res = results.iloc[0]
        # BG/NBD cannot estimate dropout from a single purchase: it always
        # returns 100% active. Report null instead of a misleading certainty.
        has_repeat = payload.frequency > 0
        return {
            "customer_id": int(res['customer_id']),
            "probability_already_inactive": (
                round(float(res['p_churn']), 4) if has_repeat else None
            ),
            "no_purchase_probability_90d": round(float(res['p_no_purchase']), 4),
            "p_active": round(float(res['p_active']), 4) if has_repeat else None,
            "days_since_last_purchase": round(float(res['days_since_last_purchase']), 1),
            "risk_reason": res['risk_reason'],
            "predicted_90d_purchases": round(float(res['predicted_purchases']), 2),
            "predicted_90d_clv": round(float(res['predicted_clv']), 2)
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed") from exc