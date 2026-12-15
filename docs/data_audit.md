# Data Audit and Cleaning Report

## 1. Raw Dataset Overview

I ran `audit_orders` on `data/raw/orders.csv` before any cleaning.

- **Shape:** 4,080 rows x 21 columns
- **Exact duplicate rows:** 80 (leaving 4,000 unique orders across 1,048 distinct customers)
- **Target (`refund_requested`):** 427 of the 4,000 unique orders are 1 (10.675%)

### Column Types and Missing Values

| Column | Dtype | Missing (Raw) |
| --- | --- | ---: |
| `order_id` | str | 0 |
| `customer_id` | str | 0 |
| `order_date` | str | 0 |
| `order_hour` | int64 | 0 |
| `city` | str | 0 |
| `city_tier` | str | 0 |
| `cuisine_category` | str | 0 |
| `membership_level` | str | 0 |
| `payment_mode` | str | 0 |
| `weather` | str | 0 |
| `items_count` | int64 | 0 |
| `order_value_inr` | int64 | 0 |
| `delivery_distance_km` | float64 | 0 |
| `promised_eta_min` | int64 | 0 |
| `actual_delivery_min` | int64 | 0 |
| `restaurant_rating` | float64 | 169 |
| `customer_age` | float64 | 195 |
| `customer_tenure_days` | int64 | 0 |
| `orders_last_90d` | int64 | 0 |
| `avg_order_value_inr` | int64 | 0 |
| `refund_requested` | int64 | 0 |

### Numeric Summary (`df.describe()` on raw orders)

| Column | Count | Mean | Std | Min | 25% | 50% | 75% | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `order_hour` | 4080 | 17.28 | 3.78 | 10.0 | 14.00 | 18.0 | 20.0 | 23.0 |
| `items_count` | 4080 | 3.59 | 1.58 | 1.0 | 2.00 | 3.0 | 5.0 | 9.0 |
| `order_value_inr` | 4080 | 397.34 | 370.40 | 95.0 | 244.75 | 312.0 | 430.0 | 8874.0 |
| `delivery_distance_km` | 4080 | 4.13 | 2.37 | 0.4 | 2.40 | 3.7 | 5.4 | 14.0 |
| `promised_eta_min` | 4080 | 36.51 | 9.92 | 15.0 | 29.00 | 35.0 | 42.0 | 80.0 |
| `actual_delivery_min` | 4080 | 50.96 | 18.84 | 13.0 | 39.00 | 49.0 | 59.0 | 290.0 |
| `restaurant_rating` | 3911 | 4.08 | 0.49 | 2.5 | 3.70 | 4.1 | 4.4 | 5.0 |
| `customer_age` | 3885 | 40.80 | 13.89 | 18.0 | 28.00 | 41.0 | 53.0 | 65.0 |
| `customer_tenure_days` | 4080 | 557.57 | 293.42 | 3.0 | 417.75 | 588.0 | 755.0 | 1309.0 |
| `orders_last_90d` | 4080 | 10.91 | 5.78 | 1.0 | 5.00 | 13.0 | 15.0 | 22.0 |
| `avg_order_value_inr` | 4080 | 370.72 | 184.17 | 156.0 | 262.00 | 298.5 | 355.0 | 963.0 |
| `refund_requested` | 4080 | 0.11 | 0.31 | 0.0 | 0.00 | 0.0 | 0.0 | 1.0 |

## 2. Cleaning Decisions (`clean_orders`)

1. **Duplicate removal:** I dropped the 80 exact duplicate rows using `keep="first"`, leaving 4,000 rows and 4,000 unique `order_id` values.
2. **Date parsing:** `order_date` is stored as `DD-MM-YYYY` text, so I parsed it with `pd.to_datetime(..., format="%d-%m-%Y")`.
3. **Missing `restaurant_rating` (169 raw, 165 after deduplication):** I filled missing ratings with the median (`4.1`). Ratings are slightly left-skewed (-0.14) and capped between 2.5 and 5.0, so the median sits right at the typical rating without getting pulled down by low-rated outliers.
4. **Missing `customer_age` (195 raw, 189 after deduplication):** I filled missing ages with the median (`41.0`). Age spans 18 to 65 and the median gives a clean whole-number middle value.
5. **High-value outlier flag (`is_high_value_order`):** Using the 1.5 x IQR rule on `order_value_inr` (Q1 = 245.0, Q3 = 429.0, upper fence = 705.0), 410 orders (~10.25%) are flagged as `True`. Deleting these 410 rows would be wrong because most of them are genuine high-ticket orders (plus the 8 extreme orders between INR 4,500 and 9,000), and care teams need to see large orders rather than hide them.

After cleaning, `data/processed/orders_clean.csv` has **4,000 rows, 22 columns, 0 missing values, and 4,000 unique `order_id` values**.

## 3. Feature Engineering Decisions (`build_features`)

- **Distance bands (`distance_band`):** `delivery_distance_km` ranges from 0.4 to 14.0 km. I chose manual bin edges `[0.0, 3.0, 6.0, 10.0, 15.0]` with labels `0-3km`, `3-6km`, `6-10km`, and `10-15km` (`include_lowest=True`), so every single order falls into a band with zero missing values.
- **Ordinal membership (`membership_level_code`):** I mapped `Basic -> 0`, `Silver -> 1`, `Gold -> 2`. Alphabetical integer encoding would assign `Basic -> 0`, `Gold -> 1`, `Silver -> 2`, which wrongly puts `Gold` below `Silver` and breaks the real order of customer loyalty.
- **Why no scaling here:** Scaling features before splitting into train and test would leak test-set means and standard deviations into the training data. Keeping scaling inside `src/train.py` (fitted on training rows only) keeps the test set honest. As a known simplification, the cleaning medians/IQR fences in Part A and the customer segmentation in Part B are computed on all rows by design.
