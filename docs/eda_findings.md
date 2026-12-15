# Exploratory Data Analysis (EDA) Findings

All numbers below were computed on the 4,000 unique orders in `data/processed/orders_clean.csv`.

## (a) Five-Number Summary

| Feature | Min | Q1 | Median | Q3 | Max | Skewness |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `order_value_inr` | 95.0 | 245.0 | 311.0 | 429.0 | 8874.0 | 12.59 |
| `delivery_distance_km` | 0.4 | 2.4 | 3.7 | 5.4 | 14.0 | 1.06 |
| `actual_delivery_min` | 13.0 | 39.0 | 49.0 | 59.0 | 290.0 | 2.60 |
| `restaurant_rating` | 2.5 | 3.8 | 4.1 | 4.4 | 5.0 | -0.14 |

**Most skewed column:** `order_value_inr` is by far the most skewed (skewness = 12.59) because the 8 injected extreme orders between INR 4,500 and 9,000 stretch the right tail far beyond Q3 (INR 429).

## (b) Outlier Counts (1.5 x IQR Rule)

| Feature | Lower Fence | Upper Fence | Outlier Count |
| --- | ---: | ---: | ---: |
| `order_value_inr` | -31.0 | 705.0 | 410 |
| `delivery_distance_km` | -2.1 | 9.9 | 105 |
| `actual_delivery_min` | 9.0 | 89.0 | 105 |
| `restaurant_rating` | 2.9 | 5.3 | 23 |

This surprised me at first: `order_value_inr` has 410 IQR outliers even though only 8 extreme values were injected, because the right-skewed lognormal-like spend distribution naturally crosses INR 705 for larger or premium orders.

## (c) Correlation with `refund_requested`

Sorted by absolute correlation value:

| Feature | Correlation with `refund_requested` |
| --- | ---: |
| `actual_delivery_min` | 0.3323 |
| `restaurant_rating` | -0.1200 |
| `order_hour` | 0.0784 |
| `items_count` | 0.0503 |
| `avg_order_value_inr` | 0.0366 |
| `orders_last_90d` | -0.0364 |
| `customer_tenure_days` | -0.0175 |
| `delivery_distance_km` | 0.0161 |
| `promised_eta_min` | 0.0143 |
| `customer_age` | -0.0072 |
| `order_value_inr` | 0.0032 |

`actual_delivery_min` has the strongest relationship with refunds (+0.3323), followed by `restaurant_rating` (-0.1200). Raw `order_value_inr` has almost zero linear correlation (0.0032).

## (d) Refund Rate by Group

### By `city_tier`

| City Tier | Refund Rate (%) |
| --- | ---: |
| Metro | 10.053 |
| Tier-2 | 13.097 |

### By `payment_mode`

| Payment Mode | Refund Rate (%) |
| --- | ---: |
| Card | 10.767 |
| Cash on Delivery | 12.104 |
| UPI | 10.060 |
| Wallet | 11.330 |

### By `weather`

| Weather | Refund Rate (%) |
| --- | ---: |
| Clear | 9.721 |
| Rain | 14.675 |

Rainy weather pushes the refund rate up by nearly 5 percentage points (14.675% vs 9.721%), and Tier-2 cities sit about 3 percentage points higher than Metro cities (13.097% vs 10.053%).
