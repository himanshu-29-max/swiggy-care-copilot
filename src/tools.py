import os
import re
import pandas as pd

from src.predict import RISK_THRESHOLD, predict_one
from src.rag import retrieve


ORDER_ID_PATTERN = re.compile(r"^ORD\d{6}$")
_ORDERS_CACHE = None


def _get_orders_df():
    global _ORDERS_CACHE
    if _ORDERS_CACHE is None:
        _ORDERS_CACHE = pd.read_csv(os.path.join("data", "processed", "orders_clean.csv"))
    return _ORDERS_CACHE


def get_order_details(order_id):
    """Look up a cleaned order by ID and return key delivery and billing fields."""
    oid = str(order_id).strip()
    if not ORDER_ID_PATTERN.match(oid):
        return {"error": f"Malformed order ID '{oid}'. Expected ORD followed by 6 digits."}

    df = _get_orders_df()
    match = df[df["order_id"] == oid]
    if match.empty:
        return {"error": f"Order '{oid}' was not found."}

    row = match.iloc[0]
    delay = int(row["actual_delivery_min"]) - int(row["promised_eta_min"])
    return {
        "order_id": str(row["order_id"]),
        "customer_id": str(row["customer_id"]),
        "city": str(row["city"]),
        "payment_mode": str(row["payment_mode"]),
        "promised_eta_min": int(row["promised_eta_min"]),
        "actual_delivery_min": int(row["actual_delivery_min"]),
        "delay_min": delay,
        "order_value_inr": int(row["order_value_inr"]),
        "membership_level": str(row["membership_level"]),
    }


def check_delay_compensation(order_id):
    """Apply policy P01 to compute late-delivery wallet credit for an order."""
    details = get_order_details(order_id)
    if "error" in details:
        return details

    delay = details["delay_min"]
    if delay >= 60:
        amount = 100
    elif delay >= 30:
        amount = 50
    else:
        amount = 0

    return {
        "order_id": details["order_id"],
        "delay_min": delay,
        "compensation_inr": amount,
        "policy_id": "P01",
    }


def predict_refund_risk(order_id):
    """Compute refund-risk probability for an order using the champion model."""
    oid = str(order_id).strip()
    if not ORDER_ID_PATTERN.match(oid):
        return {"error": f"Malformed order ID '{oid}'. Expected ORD followed by 6 digits."}

    df = _get_orders_df()
    match = df[df["order_id"] == oid]
    if match.empty:
        return {"error": f"Order '{oid}' was not found."}

    row_dict = match.iloc[0].to_dict()
    row_dict.pop("refund_requested", None)
    prob = predict_one(row_dict, version="v2")
    return {
        "order_id": oid,
        "risk_probability": round(prob, 4),
        "risk_threshold": RISK_THRESHOLD,
        "is_high_risk": bool(prob >= RISK_THRESHOLD),
    }


def search_policy(query):
    """Retrieve the top 3 matching care policies for a natural-language query."""
    results = retrieve(query, k=3)
    return {"query": query, "results": results}
