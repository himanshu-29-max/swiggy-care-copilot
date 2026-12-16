from datetime import date
from typing import Literal, Optional

from cachetools import TTLCache
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, predict_one
from src.text import classify_ticket


MAX_SESSIONS = 500
SESSION_TTL_SEC = 1800

limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="Swiggy Care Copilot API", version="1.0.0")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

SESSIONS: TTLCache[str, Memory] = TTLCache(maxsize=MAX_SESSIONS, ttl=SESSION_TTL_SEC)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


def _get_or_create_session(session_id: str) -> Memory:
    mem = SESSIONS.get(session_id)
    if mem is None:
        mem = Memory()
    SESSIONS[session_id] = mem
    return mem


class OrderRiskRequest(BaseModel):
    order_id: str = Field(..., min_length=1, max_length=32)
    customer_id: str = Field(..., min_length=1, max_length=32)
    order_date: date
    order_hour: int = Field(..., ge=0, le=23)
    city: str = Field(..., min_length=1, max_length=64)
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal[
        "Biryani", "Chinese", "Desserts", "Fast Food", "North Indian", "South Indian"
    ]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["Card", "Cash on Delivery", "UPI", "Wallet"]
    weather: Literal["Clear", "Rain"]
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
    ticket_text: str = Field(..., min_length=1, max_length=1000)


class AskRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    session_id: str = Field(..., min_length=1, max_length=64)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_version": "v2",
        "risk_threshold": RISK_THRESHOLD,
    }


@app.post("/predict-risk")
@limiter.limit("30/minute")
def predict_risk(request: Request, payload: OrderRiskRequest):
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
@limiter.limit("30/minute")
def triage(request: Request, payload: TriageRequest):
    if not payload.ticket_text.strip():
        raise HTTPException(status_code=400, detail="ticket_text cannot be empty.")
    category, confidence = classify_ticket(payload.ticket_text)
    return {
        "category": category,
        "confidence": round(confidence, 4),
    }


@app.post("/ask")
@limiter.limit("30/minute")
def ask(request: Request, payload: AskRequest):
    if not payload.session_id.strip():
        raise HTTPException(status_code=400, detail="session_id cannot be empty.")
    session = _get_or_create_session(payload.session_id)
    result = run_agent(payload.message, session=session)
    return {
        "session_id": payload.session_id,
        "answer": result["answer"],
        "trace": result["trace"],
    }
