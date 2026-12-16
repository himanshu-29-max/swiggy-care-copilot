from collections import OrderedDict, defaultdict
from datetime import datetime
import time
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, predict_one
from src.text import classify_ticket


MAX_SESSIONS = 500
SESSION_TTL_SEC = 1800
RATE_LIMIT_MAX_REQ = 60
RATE_LIMIT_WINDOW_SEC = 60

app = FastAPI(title="Swiggy Care Copilot API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8000", "http://localhost:8000"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

SESSIONS: OrderedDict[str, tuple[Memory, float]] = OrderedDict()
_RATE_LOG: dict[str, list[float]] = defaultdict(list)


@app.middleware("http")
async def security_and_rate_limit(request: Request, call_next):
    now = time.monotonic()
    client_ip = request.client.host if request.client else "unknown"
    recent = [t for t in _RATE_LOG[client_ip] if now - t < RATE_LIMIT_WINDOW_SEC]
    if len(recent) >= RATE_LIMIT_MAX_REQ:
        _RATE_LOG[client_ip] = recent
        return JSONResponse(status_code=429, content={"detail": "Rate limit exceeded. Try again shortly."})
    recent.append(now)
    _RATE_LOG[client_ip] = recent

    response = await call_next(request)
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


def _get_or_create_session(session_id: str) -> Memory:
    now = time.monotonic()
    expired = [sid for sid, (_, ts) in SESSIONS.items() if now - ts > SESSION_TTL_SEC]
    for sid in expired:
        del SESSIONS[sid]

    if session_id in SESSIONS:
        mem, _ = SESSIONS[session_id]
        SESSIONS.move_to_end(session_id)
        SESSIONS[session_id] = (mem, now)
        return mem

    if len(SESSIONS) >= MAX_SESSIONS:
        SESSIONS.popitem(last=False)

    mem = Memory()
    SESSIONS[session_id] = (mem, now)
    return mem


class OrderRiskRequest(BaseModel):
    order_id: str = Field(..., min_length=1, max_length=32)
    customer_id: str = Field(..., min_length=1, max_length=32)
    order_date: str = Field(..., min_length=8, max_length=20)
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

    @field_validator("order_date")
    @classmethod
    def validate_order_date(cls, value: str) -> str:
        for fmt in ("%Y-%m-%d", "%d-%m-%Y"):
            try:
                datetime.strptime(value, fmt)
                return value
            except ValueError:
                continue
        raise ValueError("order_date must be in YYYY-MM-DD or DD-MM-YYYY format.")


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
    session = _get_or_create_session(payload.session_id)
    result = run_agent(payload.message, session=session)
    return {
        "session_id": payload.session_id,
        "answer": result["answer"],
        "trace": result["trace"],
    }
