# Policy Retrieval and Grounded Answers Report (Part D)

## 1. Chunking (`src/rag.py`)

- **Section chunker:** **12 chunks** (one per policy `P01` to `P12`, keeping the policy ID with the chunk).
- **Fixed-size chunker (200 characters):** **15 chunks** over the full `data/raw/policies.md` text.

### Three Fixed-Size Chunks Cut Mid-Word or Mid-Sentence

1. **`F001`**: `' more after the\npromised ETA, the credit is 100 INR. Credits are added automatically within 24\nhours and do not need a request.\n\n## P02 - Refund Timelines\nApproved refunds go back to the original paym'` — starts mid-sentence and ends mid-word (`paym`), mixing P01's credit rules with P02's payment methods.
2. **`F003`**: `'aced.\n\n## P03 - Missing or Wrong Items\nA missing or incorrect item must be reported within 2 hours of delivery. Care will\neither refund the value of the affected item or arrange a replacement delivery'` — starts mid-word (`aced` from `placed`) and cuts off before `"whichever the customer prefers"`.
3. **`F005`**: `'und of up to 100 percent of the\naffected item value and the restaurant is flagged for review.\n\n## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the am'` — starts mid-word (`und` from `refund`) and cuts off mid-word (`am` from `amount`), losing P05's 48-hour reversal rule.

Cutting mid-word and mid-sentence breaks numbers, conditions, and policy boundaries, which hurts both embedding quality and answer completeness.

## 2. Embeddings and Cosine Similarity

Both chunk sets were embedded with `all-MiniLM-L6-v2` (verified 384 columns). I implemented `cosine_sim(a, b)` from the dot product and vector magnitudes and checked it against `sklearn.metrics.pairwise.cosine_similarity` on 24 pairs:

- **Largest absolute difference:** `7.95e-08` (well within `1e-6`).

## 3. Retrieval Evaluation (12 In-Scope Questions)

| # | Question | Gold | Section Top-1 | Fixed-Size Top-1 | Keyword Top-1 |
| ---: | --- | --- | --- | --- | --- |
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 (0.446) | P04 (0.410) | P04 (2) |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P02 (0.534) | P02 (0.482) | P05 (1) |
| 3 | They forgot to include my raita | P03 | P03 (0.308) | P03 (0.274) | P01 (0) |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 (0.276) | P04 (0.249) | P04 (1) |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P05 (0.519) | P05 (0.471) | P02 (2) |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P06 (0.551) | P06 (0.499) | P01 (1) |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 (0.409) | P07 (0.478) | P07 (3) |
| 8 | Can I use two coupons together? | P08 | P08 (0.425) | P08 (0.380) | P01 (0) |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 (0.491) | P09 (0.365) | P09 (2) |
| 10 | The app freezes whenever I open the cart | P10 | P10 (0.531) | P10 (0.411) | P10 (1) |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 (0.662) | P06 (0.484) | P11 (4) |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 (0.332) | P12 (0.304) | P02 (1) |

| Method | Hit@1 | Hit@3 |
| --- | --- | --- |
| **Section Chunker (MiniLM)** | 10 / 12 (83.3%) | 11 / 12 (91.7%) |
| **Fixed-Size 200c (MiniLM)** | 10 / 12 (83.3%) | 11 / 12 (91.7%) |
| **Keyword Baseline** | 5 / 12 (41.7%) | 8 / 12 (66.7%) |

### Vocabulary Gaps (Keyword Fails, Semantic Succeeds)

- **Q2:** `"money is back"` vs `"refund timelines"` / `"business days"`.
- **Q3:** `"forgot"` / `"raita"` vs `"missing or incorrect item"`.
- **Q5:** `"UPI"` and `"amount"` matched P02's keywords instead of P05's `"deducted ... not confirmed"`.
- **Q6:** `"3000 rupee"` / `"pay by cash"` vs `"Cash on Delivery"` / `"2000 INR"`.
- **Q8:** `"coupons"` vs `"promo code"`.

### Semantic Failures

- **Q1 (P01 -> P04):** `"food reached after an hour"` overlapped semantically with P04's `"food ... within 1 hour of delivery"` instead of P01's `"60 minutes ... promised ETA"`.
- **Q12 (P12 -> P03):** `"three days"` and `"who do I talk to"` did not match P12's `"48 hours"` and `"senior care executive"`, so it drifted to P03.

## 4. Hallucination Check (`src/llm.py`)

I set **`MIN_SCORE = 0.25`** based on the clear gap between the highest out-of-scope score (**0.1381**) and the lowest in-scope score (**0.2760**).

| Query | Type | Top-1 Policy | Top-1 Score | `answer()` Result |
| --- | --- | --- | ---: | --- |
| Q01 | In-scope (P01) | P04 | 0.446 | Answered `[P04]` (wrong policy) |
| Q02 | In-scope (P02) | P02 | 0.534 | Answered `[P02]` |
| Q03 | In-scope (P03) | P03 | 0.308 | Answered `[P03]` |
| Q04 | In-scope (P04) | P04 | 0.276 | Answered `[P04]` |
| Q05 | In-scope (P05) | P05 | 0.519 | Answered `[P05]` |
| Q06 | In-scope (P06) | P06 | 0.551 | Answered `[P06]` |
| Q07 | In-scope (P07) | P07 | 0.409 | Answered `[P07]` |
| Q08 | In-scope (P08) | P08 | 0.425 | Answered `[P08]` |
| Q09 | In-scope (P09) | P09 | 0.491 | Answered `[P09]` |
| Q10 | In-scope (P10) | P10 | 0.531 | Answered `[P10]` |
| Q11 | In-scope (P11) | P11 | 0.662 | Answered `[P11]` |
| Q12 | In-scope (P12) | P03 | 0.332 | Answered `[P03]` (wrong policy) |
| What is the capital of Australia? | Out-of-scope | P11 | 0.0207 | `No policy found for this question.` |
| Recommend a good laptop under 60000 rupees | Out-of-scope | P10 | 0.1381 | `No policy found for this question.` |
| How do I invest in mutual funds? | Out-of-scope | P02 | 0.0462 | `No policy found for this question.` |

- **In-scope accuracy:** **10 / 12** returned the exact right policy ID (`P02` to `P11`).
- **In-scope wrongly refused:** **0 / 12** (all 12 scored above `0.25`).
- **Out-of-scope refused:** **3 / 3** returned exactly `No policy found for this question.`.

## 5. RAG vs Fine-Tuning

Care policies change often—for example, Swiggy can update the 30-minute and 60-minute delay thresholds or the INR 50/100 credit amounts at any time. With retrieval (RAG), updating `policies.md` and re-embedding 12 short sections takes seconds and immediately reflects the new rules without touching model weights. Fine-tuning a language model on old policy text would freeze outdated numbers inside the weights and require collecting new training pairs and retraining whenever a rule changes. Retrieval also forces the answer to cite a visible source tag like `[P01]`, which makes audits easy. On the other hand, a trained model is much better than retrieval for **refund-risk prediction (Part B)**, because predicting whether an order will end in a refund requires combining numeric patterns like delay minutes, rating, and tenure rather than looking up a written rule.
