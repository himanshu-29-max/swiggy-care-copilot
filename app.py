from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, predict_one
from src.text import classify_ticket


app = FastAPI(title="Swiggy Care Copilot API", version="1.0.0")

SESSIONS: dict[str, Memory] = {}


class OrderRiskRequest(BaseModel):
    order_id: str = Field(..., min_length=1)
    customer_id: str = Field(..., min_length=1)
    order_date: str = Field(..., min_length=1)
    order_hour: int = Field(..., ge=0, le=23)
    city: str = Field(..., min_length=1)
    city_tier: str = Field(..., min_length=1)
    cuisine_category: str = Field(..., min_length=1)
    membership_level: str = Field(..., min_length=1)
    payment_mode: str = Field(..., min_length=1)
    weather: str = Field(..., min_length=1)
    items_count: int = Field(..., ge=1)
    order_value_inr: int = Field(..., gt=0)
    delivery_distance_km: float = Field(..., gt=0)
    promised_eta_min: int = Field(..., gt=0)
    actual_delivery_min: int = Field(..., gt=0)
    restaurant_rating: float = Field(..., ge=1.0, le=5.0)
    customer_age: float = Field(..., ge=18.0, le=100.0)
    customer_tenure_days: int = Field(..., ge=0)
    orders_last_90d: int = Field(..., ge=0)
    avg_order_value_inr: int = Field(..., gt=0)
    is_high_value_order: Optional[bool] = None


class TriageRequest(BaseModel):
    ticket_text: str = Field(..., min_length=1)


class AskRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_version": "v2",
        "risk_threshold": RISK_THRESHOLD,
    }


@app.post("/predict-risk")
def predict_risk(payload: OrderRiskRequest):
    order_dict = payload.model_dump()
    if order_dict["is_high_value_order"] is None:
        order_dict.pop("is_high_value_order")
    prob = predict_one(order_dict, version="v2")
    return {
        "order_id": payload.order_id,
        "risk_probability": round(prob, 4),
        "risk_threshold": RISK_THRESHOLD,
        "is_high_risk": bool(prob >= RISK_THRESHOLD),
    }


@app.post("/triage")
def triage(payload: TriageRequest):
    if not payload.ticket_text.strip():
        raise HTTPException(status_code=400, detail="ticket_text cannot be empty.")
    category, confidence = classify_ticket(payload.ticket_text)
    return {
        "category": category,
        "confidence": round(confidence, 4),
    }


@app.post("/ask")
def ask(payload: AskRequest):
    if not payload.session_id.strip():
        raise HTTPException(status_code=400, detail="session_id cannot be empty.")
    if payload.session_id not in SESSIONS:
        SESSIONS[payload.session_id] = Memory()
    session = SESSIONS[payload.session_id]
    result = run_agent(payload.message, session=session)
    return {
        "session_id": payload.session_id,
        "answer": result["answer"],
        "trace": result["trace"],
    }
