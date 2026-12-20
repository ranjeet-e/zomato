"""FastAPI service wrapping ETA regression, cancellation risk, and RAG support assistant."""

from contextlib import asynccontextmanager
import json
from pathlib import Path
import time
from typing import Literal
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import joblib
import pandas as pd
from pydantic import BaseModel, Field

from app.assistant import REFUSAL_TEXT, answer as assistant_answer
from guardrails.input_guard import check_input
from guardrails.output_guard import sanitize_output
from mlops.monitoring import MetricsTracker
from src.features import FEATURE_COLUMNS

ETA_VERSION = "eta_lasso_v1"
CANCEL_VERSION = "cancel_logreg_v1"
SUPPORT_VERSION = "support_qwen_rag_v1"

state: dict = {}
tracker = MetricsTracker()


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["eta_pipeline"] = joblib.load("models/eta_pipeline.joblib")
    state["cancel_pipeline"] = joblib.load("models/cancel_pipeline.joblib")
    thresh_obj = json.loads(Path("models/cancel_threshold.json").read_text(encoding="utf-8"))
    state["cancel_threshold"] = float(thresh_obj["threshold"])
    yield
    state.clear()


app = FastAPI(title="Zomato Order Intelligence API", version="1.0.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    tracker.record_error()
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


class OrderRequest(BaseModel):
    restaurant_id: int = Field(..., ge=1)
    order_ts: str
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    distance_km: float = Field(..., gt=0)
    prep_time_min: float = Field(..., gt=0)
    rider_load: float = Field(..., ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int = Field(..., ge=0, le=1)


class SupportRequest(BaseModel):
    question: str = Field(..., min_length=1)


@app.get("/")
def root():
    return {"message": "Welcome to the Zomato Order Intelligence Platform API"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {
        "models": {
            "eta": {"name": "LassoRegressor", "version": ETA_VERSION},
            "cancel_risk": {
                "name": "LogisticRegression",
                "version": CANCEL_VERSION,
                "threshold": state.get("cancel_threshold", 0.12),
            },
            "support_assistant": {"name": "Hybrid+CrossEncoder+Qwen2.5-0.5B", "version": SUPPORT_VERSION},
        },
        "features": FEATURE_COLUMNS,
        "monitoring": tracker.summary(),
    }


@app.post("/predict/eta")
def predict_eta(order: OrderRequest):
    t0 = time.perf_counter()
    df = pd.DataFrame([order.model_dump()])
    eta_val = float(state["eta_pipeline"].predict(df)[0])
    latency_ms = (time.perf_counter() - t0) * 1000.0
    tracker.record_prediction(
        endpoint="/predict/eta",
        model_version=ETA_VERSION,
        prediction=round(eta_val, 6),
        confidence=0.8901,
        latency_ms=latency_ms,
    )
    return {"eta_minutes": eta_val, "model_version": ETA_VERSION}


@app.post("/predict/cancel-risk")
def predict_cancel_risk(order: OrderRequest):
    t0 = time.perf_counter()
    df = pd.DataFrame([order.model_dump()])
    prob = float(state["cancel_pipeline"].predict_proba(df)[0, 1])
    thresh = float(state["cancel_threshold"])
    flagged = bool(prob >= thresh)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    tracker.record_prediction(
        endpoint="/predict/cancel-risk",
        model_version=CANCEL_VERSION,
        prediction=round(prob, 6),
        confidence=max(prob, 1.0 - prob),
        latency_ms=latency_ms,
        cancel_flag=flagged,
    )
    return {
        "cancel_probability": prob,
        "flag": flagged,
        "threshold": thresh,
        "model_version": CANCEL_VERSION,
    }


@app.post("/support/ask")
def support_ask(req: SupportRequest):
    t0 = time.perf_counter()
    in_res = check_input(req.question, model_fn=None)
    if in_res["blocked"]:
        msg = in_res["harmful"]["refusal_message"] or "Request refused due to safety/injection policy."
        out_res = sanitize_output(msg)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        tracker.record_prediction("/support/ask", SUPPORT_VERSION, "refused", 1.0, latency_ms)
        return {
            "answer": out_res["text"],
            "refused": True,
            "sources": [],
            "guardrail_decisions": {"input": in_res, "threshold_refused": False, "output": out_res},
        }

    try:
        res = assistant_answer(req.question, threshold=0.30, apply_guardrails=False)
    except Exception:
        res = {"answer": REFUSAL_TEXT, "refused": True, "sources": [], "top_dense_sim": 0.0}

    out_res = sanitize_output(res["answer"])
    latency_ms = (time.perf_counter() - t0) * 1000.0
    tracker.record_prediction(
        "/support/ask",
        SUPPORT_VERSION,
        "refused" if res["refused"] else "answered",
        float(res.get("top_dense_sim", 0.0)),
        latency_ms,
    )
    return {
        "answer": out_res["text"],
        "refused": bool(res["refused"]),
        "sources": res["sources"],
        "guardrail_decisions": {"input": in_res, "threshold_refused": bool(res["refused"]), "output": out_res},
    }
