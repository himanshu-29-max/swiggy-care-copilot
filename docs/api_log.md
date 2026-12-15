# API Request Log and Batch vs Real-Time Benchmark (Part F)

## 1. Server Start Command

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

## 2. Live Endpoint Request/Response Log

### `GET /health` (200 OK — 655.52 ms)

Response:
```json
{"status":"ok","model_version":"v2","risk_threshold":0.2}
```

### `POST /predict-risk`

**Call 1 (Valid — High Risk, HTTP 200, 930.50 ms):**
Request:
```json
{"order_id": "ORD000266", "customer_id": "C0861", "order_date": "2026-05-08", "order_hour": 22, "city": "Bengaluru", "city_tier": "Metro", "cuisine_category": "North Indian", "membership_level": "Gold", "payment_mode": "UPI", "weather": "Clear", "items_count": 2, "order_value_inr": 406, "delivery_distance_km": 2.5, "promised_eta_min": 30, "actual_delivery_min": 134, "restaurant_rating": 3.7, "customer_age": 35.0, "customer_tenure_days": 899, "orders_last_90d": 15, "avg_order_value_inr": 338}
```
Response:
```json
{"order_id":"ORD000266","risk_probability":0.785,"risk_threshold":0.2,"is_high_risk":true}
```

**Call 2 (Valid — Low Risk, HTTP 200, 723.65 ms):**
Request:
```json
{"order_id": "ORD000002", "customer_id": "C0973", "order_date": "2026-06-02", "order_hour": 16, "city": "Hyderabad", "city_tier": "Metro", "cuisine_category": "Fast Food", "membership_level": "Silver", "payment_mode": "UPI", "weather": "Rain", "items_count": 6, "order_value_inr": 688, "delivery_distance_km": 3.5, "promised_eta_min": 29, "actual_delivery_min": 37, "restaurant_rating": 3.2, "customer_age": 26.0, "customer_tenure_days": 347, "orders_last_90d": 8, "avg_order_value_inr": 811}
```
Response:
```json
{"order_id":"ORD000002","risk_probability":0.0841,"risk_threshold":0.2,"is_high_risk":false}
```

**Call 3 (Invalid — Negative `order_value_inr`, HTTP 422, 661.68 ms):**
Request:
```json
{"order_id": "ORD000266", "customer_id": "C0861", "order_date": "2026-05-08", "order_hour": 22, "city": "Bengaluru", "city_tier": "Metro", "cuisine_category": "North Indian", "membership_level": "Gold", "payment_mode": "UPI", "weather": "Clear", "items_count": 2, "order_value_inr": -100, "delivery_distance_km": 2.5, "promised_eta_min": 30, "actual_delivery_min": 134, "restaurant_rating": 3.7, "customer_age": 35.0, "customer_tenure_days": 899, "orders_last_90d": 15, "avg_order_value_inr": 338}
```
Response:
```json
{"detail":[{"type":"greater_than","loc":["body","order_value_inr"],"msg":"Input should be greater than 0","input":-100,"ctx":{"gt":0}}]}
```

### `POST /triage`

**Call 1 (Valid — Late Delivery, HTTP 200, 692.81 ms):**
Request:
```json
{"ticket_text": "my order has not arrived and it is late"}
```
Response:
```json
{"category":"late_delivery","confidence":0.5967}
```

**Call 2 (Valid — Payment Failure, HTTP 200, 671.79 ms):**
Request:
```json
{"ticket_text": "money got debited twice from my upi account"}
```
Response:
```json
{"category":"payment_failure","confidence":0.7563}
```

**Call 3 (Invalid — Whitespace Ticket, HTTP 400, 664.73 ms):**
Request:
```json
{"ticket_text": "   "}
```
Response:
```json
{"detail":"ticket_text cannot be empty."}
```

### `POST /ask`

**Call 1 (Valid — Order + Delay Compensation, HTTP 200, 3417.19 ms):**
Request:
```json
{"message": "ORD000266 was delivered so late, what do I get?", "session_id": "demo1"}
```
Response:
```json
{"session_id":"demo1","answer":"Order ORD000266 had a delay of 104 minutes (promised 30 min, actual 134 min). Under P01 late delivery compensation, the credit is INR 100. Refund risk probability is 0.785. [P01]","trace":[{"thought":"Order ID ORD000266 is present (explicit or remembered); fetch order details first.","action":"get_order_details","action_input":{"order_id":"ORD000266"},"observation":{"order_id":"ORD000266","customer_id":"C0861","city":"Bengaluru","payment_mode":"UPI","promised_eta_min":30,"actual_delivery_min":134,"delay_min":104,"order_value_inr":406,"membership_level":"Gold"}},{"thought":"Order ORD000266 found; check P01 delay compensation.","action":"check_delay_compensation","action_input":{"order_id":"ORD000266"},"observation":{"order_id":"ORD000266","delay_min":104,"compensation_inr":100,"policy_id":"P01"}},{"thought":"Also check refund-risk score for ORD000266.","action":"predict_refund_risk","action_input":{"order_id":"ORD000266"},"observation":{"order_id":"ORD000266","risk_probability":0.785,"risk_threshold":0.2,"is_high_risk":true}}]}
```

**Call 2 (Valid — Policy Question, HTTP 200, 926.86 ms):**
Request:
```json
{"message": "How long does a card refund take?", "session_id": "demo1"}
```
Response:
```json
{"session_id":"demo1","answer":"Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]","trace":[{"thought":"No order ID provided (predicted category=refund_status, conf=0.34); search policy handbook.","action":"search_policy","action_input":{"query":"How long does a card refund take?"},"observation":{"query":"How long does a card refund take?","results":[{"id":"P02","text":"## P02 - Refund Timelines\nApproved refunds go back to the original payment method. Wallet refunds are\ninstant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7\nbusiness days. Refund timelines start when the refund is approved, not when the\norder was placed.","score":0.7221833702481465},{"id":"P01","text":"## P01 - Late Delivery Compensation\nWhen an order arrives 30 minutes or more after the promised ETA, the customer\nreceives a 50 INR wallet credit. When it arrives 60 minutes or more after the\npromised ETA, the credit is 100 INR. Credits are added automatically within 24\nhours and do not need a request.","score":0.3789563768347594},{"id":"P05","text":"## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the amount is reversed\nautomatically within 48 hours. If the reversal has not appeared after 48 hours,\nthe customer should contact care with the transaction reference.","score":0.37238784627830895}]}}]}
```

**Call 3 (Invalid — Empty `session_id`, HTTP 422, 996.52 ms):**
Request:
```json
{"message": "hello", "session_id": ""}
```
Response:
```json
{"detail":[{"type":"string_too_short","loc":["body","session_id"],"msg":"String should have at least 1 character","input":"","ctx":{"min_length":1}}]}
```

## 3. Batch vs Real-Time Prediction Benchmark (`src/predict.py`)

| Mode | Scope | Total Time (ms) | Per-Order Time (ms) |
| --- | --- | ---: | ---: |
| Real-time (`predict_one`) | Average over 100 calls | 7199.10 | 71.9910 |
| Batch (`predict_batch`) | 4,000 orders in one run | 198.62 | 0.0497 |

- **Agreement check (20 orders, in-memory):** Max absolute probability difference between `predict_one` and `predict_batch` is `0.00e+00` (well within `1e-9`).
- **When to use each mode:** Real-time `predict_one` fits live customer chat in `/ask` or `/predict-risk`, where an agent needs an answer for one order right away while the customer is waiting. Batch `predict_batch` is over 1,400x faster per order (0.0497 ms vs 71.99 ms) because pandas and XGBoost vectorize across all rows at once, so it suits an overnight proactive-outreach job that scores thousands of completed orders for morning care review.
