# Care Agent Report (Part E)

## 1. Tool-Selection Rule Table (`src/agent.py`)

`run_agent(message, session)` runs four stages in order: **Perceive**, **Reason**, **Act**, **Observe**.

| Condition (Reason stage) | Tools Called | Notes |
| --- | --- | --- |
| Empty or whitespace-only message | None (`refuse`) | Polite refusal, no tool called |
| Malformed order ID (does not match `ORD\d{6}`) | None (`refuse`) | Polite refusal, no tool called |
| Memory question (`remind me`, `what is my name`, `which order`, `what did i ask`, `earlier`) | None (`memory_lookup`) | Uses `key_facts` and `vector_memory.recall`, tagged `[MEMORY]` |
| Greeting / intro without order or policy keywords | None (`memory_lookup`) | Acknowledges `key_facts` (`name`, `city`) |
| Explicit valid `ORD\d{6}` OR remembered `last_order_id` with lateness/compensation words | `get_order_details` -> (if found) `check_delay_compensation`, `predict_refund_risk` | If `get_order_details` returns `error`, stops immediately and refuses |
| Any other valid message (no order ID) | `search_policy` | Uses `MIN_SCORE = 0.25` to answer or refuse |

## 2. Validation Behaviour (Three Cases)

1. **Malformed order ID (`"Where is ORD00026?"`):**
   - Tools called: `[]` (only `refuse` in trace, no tool called).
   - Answer: `The order ID 'ORD00026' is not valid. Please share an order ID in the format ORD followed by 6 digits (for example, ORD000266).`
2. **Empty / whitespace message (`"   "`):**
   - Tools called: `[]` (only `refuse` in trace, no tool called).
   - Answer: `Please provide a message or order ID so I can help you.`
3. **Well-formed unknown order ID (`"ORD999999 never reached me"`):**
   - Tools called: `['get_order_details']` (called once, returned not-found error, no other tool called).
   - Answer: `Sorry, I could not find order ORD999999 in our records. Please double-check the order ID.`

## 3. 12-Turn Scripted Session Transcript

`MAX_CONTEXT_TOKENS = 150` (whitespace-separated words). Older turns are dropped from `history_for_prompt()` starting at Turn 5, while `key_facts` and `vector_memory` keep everything.

| Turn | User Message | Tools / Action | Buffer Tokens | Dropped Turns | Recalled Turns | Agent Answer |
| ---: | --- | --- | ---: | ---: | --- | --- |
| 1 | `Hi, I am Aarav from Pune.` | `memory_lookup` | 23 | 0 | - | Hello Aarav from Pune! How can I help with your Swiggy order or care question today? [MEMORY] |
| 2 | `My order ORD000266 was very late.` | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 59 | 0 | T1 (0.1524) | Order ORD000266 had a delay of 104 minutes (promised 30 min, actual 134 min). Under P01 late delivery compensation, the credit is INR 100. Refund risk probability is 0.785. [P01] |
| 3 | `Will I get any compensation for it?` | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 96 | 0 | T2 (0.1132), T1 (0.0451) | Order ORD000266 had a delay of 104 minutes (promised 30 min, actual 134 min). Under P01 late delivery compensation, the credit is INR 100. Refund risk probability is 0.785. [P01] |
| 4 | `Also what is the refund timeline for UPI?` | `search_policy` | 149 | 0 | T2 (0.2707), T3 (0.2178) | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] |
| 5 | `Can I use two promo codes next time?` | `search_policy` | 125 | 4 | T2 (0.2399), T3 (0.1533) | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] |
| 6 | `How do I change my registered mobile number?` | `search_policy` | 130 | 6 | T5 (0.2203), T2 (0.1347) | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] |
| 7 | `Do Gold members get free delivery?` | `search_policy` | 115 | 8 | T2 (0.1921), T3 (0.1879) | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] |
| 8 | `The app freezes on the cart page.` | `search_policy` | 148 | 9 | T2 (0.1882), T7 (0.1296) | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] |
| 9 | `What is the cancellation fee after the restaurant accepts?` | `search_policy` | 131 | 12 | T4 (0.3241), T7 (0.3065) | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] |
| 10 | `Is Cash on Delivery allowed for a 2500 rupee order?` | `search_policy` | 134 | 14 | T7 (0.4200), T9 (0.2303) | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] |
| 11 | `Remind me which order I complained about and what is my name?` | `memory_lookup` | 120 | 16 | T2 (0.4922), T3 (0.1880) | Your name is Aarav (from Pune) and the order you complained about is ORD000266. [MEMORY] |
| 12 | `What did I ask earlier about changing my number?` | `memory_lookup` | 145 | 16 | **T6 (0.5552)**, T11 (0.3059) | In turn 6 (similarity 0.5552), you asked: How do I change my registered mobile number? [MEMORY] |

- **Turn 3:** Answered from **`key_facts`** (`last_order_id = ORD000266`), returning delay 104 minutes and INR 100 under P01.
- **Turn 11:** Earlier turns (16 buffer entries) were already dropped from the 150-token buffer view, so **`key_facts`** supplied `name = Aarav`, `city = Pune`, and `last_order_id = ORD000266`.
- **Turn 12:** **`vector_memory`** (`recall`) retrieved Turn 6 (`"How do I change my registered mobile number?"`) with cosine similarity **0.5552**.

## 4. Eight Single-Message Scenarios (Fresh Session Each)

| # | Message | Tools Called | Result | Expected | Match? |
| ---: | --- | --- | --- | --- | --- |
| 1 | `ORD000266 was delivered so late, what do I get?` | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | delay 104, INR 100, `[P01]` | delay 104, INR 100, P01 | Yes |
| 2 | `Order ORD000047 arrived late` | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | delay 58, INR 50, `[P01]` | delay 58, INR 50, P01 | Yes |
| 3 | `ORD000009 reached after a long wait` | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | delay 30, INR 50, `[P01]` | delay 30, INR 50, P01 | Yes |
| 4 | `ORD000001 was a bit late` | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | delay 29, INR 0, `[P01]` | delay 29, INR 0 | Yes |
| 5 | `ORD000002 was fine, just checking the status` | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | delay 8, INR 0, `[P01]` | delay 8, INR 0 | Yes |
| 6 | `ORD999999 never reached me` | `get_order_details` only | Not-found error + polite refusal | Only `get_order_details`, polite refusal | Yes |
| 7 | `Where is ORD00026?` | None (`refuse`) | Polite refusal for malformed ID | Malformed ID rejected, no tool | Yes |
| 8 | `How long does a card refund take?` | `search_policy` | Card refunds 5 to 7 business days `[P02]` | `search_policy`, cites P02 | Yes |

## 5. Single Agent vs Multi-Agent Design

I built a single agent here because the care workflow has only four deterministic tools, one shared memory object, and a short rule table, so one loop is easy to trace and debug. Adding multiple agents now would only add extra latency and message-passing boilerplate without improving accuracy. I would split into multiple agents if Swiggy needed separate teams for live order actions (issuing real refunds or calling restaurant APIs), policy compliance checks, and fraud escalation. If split, I would use three agents: a **Triage Agent** (classifies the ticket and extracts entities, handing `{category, order_id}` to the specialist), an **Order Resolution Agent** (runs order lookup, compensation, and risk scoring, handing `{order_summary, risk_flag}` to escalation if needed), and a **Policy & Escalation Agent** (queries `policies.md`, checks P12 human-review rules, and drafts the final grounded reply).
