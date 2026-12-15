# Modelling Report (Part B)

## 1. Customer Segmentation (`src/segments.py`)

I built a customer-level table of **1,048 distinct customers** using `orders_last_90d`, `avg_order_value_inr`, and `customer_tenure_days`, standardised all three columns, and ran K-Means (`random_state=42`) for K = 2 to 6.

| K | Inertia | Silhouette Score |
| ---: | ---: | ---: |
| 2 | 1473.63 | 0.5337 |
| 3 | 465.91 | 0.7000 |
| 4 | 362.45 | 0.5825 |
| 5 | 305.23 | 0.5777 |
| 6 | 260.35 | 0.4919 |

**Choice of K:** I chose **K = 3**. Inertia drops sharply from 1473.63 at K = 2 to 465.91 at K = 3 and flattens after that, while the silhouette score peaks at 0.7000 at K = 3 before falling to 0.5825 at K = 4. Both measures point cleanly to three natural customer groups.

### Segment Profiles (K = 3)

| Segment | Business Name | Customers | Mean Orders (90d) | Mean AOV (INR) | Mean Tenure (days) | Order Refund Rate (%) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | New Occasional | 366 | 2.22 | 325.95 | 60.99 | 11.41 |
| 1 | Loyal Regulars | 412 | 14.00 | 278.58 | 704.57 | 9.90 |
| 2 | High-Ticket Occasional | 270 | 5.12 | 740.00 | 510.99 | 12.78 |

## 2. Train / Test Split (`src/train.py`)

I split `data/processed/orders_model.csv` (4,000 rows) 80/20 stratified on `refund_requested` with `random_state=42`:

- **Train set:** 3,200 rows (2,858 non-refund, 342 refund — 10.688% positive)
- **Test set:** 800 rows (715 non-refund, 85 refund — 10.625% positive)

## 3. Baselines and Why Accuracy Is Misleading

A dummy model that always predicts "no refund" achieves **0.8938 (89.38%) accuracy** on the test set. Accuracy is a poor metric here because 89.38% of orders are non-refunds, so a useless model that misses every single refund still looks almost 90% accurate. Precision, recall, F1, and ROC AUC are much better because they measure how well the model actually catches the minority refund class.

### Logistic Regression Test Confusion Matrix (threshold = 0.5)

| Actual \ Predicted | Predicted 0 (No Refund) | Predicted 1 (Refund) |
| --- | ---: | ---: |
| **Actual 0 (No Refund)** | 713 | 2 |
| **Actual 1 (Refund)** | 67 | 18 |

On the test set at threshold 0.5, Logistic Regression gets precision **0.9000**, recall **0.2118**, F1 **0.3429**, and ROC AUC **0.7919**.

## 4. Model Comparison and 5-Fold Cross-Validation

| Model | Train ROC AUC | 5-Fold CV ROC AUC (Mean +/- Std) | Train-vs-CV Gap | Test Precision | Test Recall | Test F1 | Test ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.7886 | 0.7618 +/- 0.0261 | 0.0268 | 0.9000 | 0.2118 | 0.3429 | 0.7919 |
| Random Forest | 1.0000 | 0.7380 +/- 0.0203 | 0.2620 | 0.9412 | 0.1882 | 0.3137 | 0.7422 |
| XGBoost | 1.0000 | 0.7084 +/- 0.0202 | 0.2916 | 0.6538 | 0.2000 | 0.3063 | 0.7018 |

- **Logistic Regression:** Small gap (0.0268), so it generalizes well with little overfitting.
- **Random Forest:** Train ROC AUC is 1.0000 vs CV 0.7380 (gap = 0.2620), showing clear overfitting from unpruned trees.
- **XGBoost:** Train ROC AUC is 1.0000 vs CV 0.7084 (gap = 0.2916), showing strong overfitting with default depth and learning rate.

## 5. Hyperparameter Tuning

I tuned Random Forest with `GridSearchCV` (36 combinations: `n_estimators` in [100, 200, 300], `max_depth` in [4, 6, 8, None], `min_samples_leaf` in [1, 3, 5]) and XGBoost with `RandomizedSearchCV` (`n_iter=20`, `random_state=42`). Both used 5-fold stratified CV on the training set with `scoring="roc_auc"`. I chose `roc_auc` because it evaluates probability ranking across all thresholds without being distorted by the 10.7% class imbalance.

| Model | Combinations Evaluated | Best Params | 5-Fold CV ROC AUC | Test Precision | Test Recall | Test F1 | Test ROC AUC |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Tuned Random Forest | 36 | `max_depth=6, min_samples_leaf=5, n_estimators=300` | 0.7620 | 1.0000 | 0.1765 | 0.3000 | 0.7800 |
| Tuned XGBoost | 20 | `subsample=0.7, n_estimators=300, min_child_weight=3, max_depth=2, learning_rate=0.02, colsample_bytree=0.7` | 0.7740 | 0.9444 | 0.2000 | 0.3301 | 0.7922 |

**Champion choice:** I selected **Tuned XGBoost** as the champion based on its higher 5-fold CV ROC AUC (**0.7740** vs 0.7620), not by looking at test scores.

## 6. Decision Threshold with Cost Model

Cost model: False Positive = INR 15 (proactive check), False Negative = INR 120 (unprevented refund).

| Threshold | TP | FP | FN | TN | Precision | Recall | F1 | Total Cost (INR) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.2 | 38 | 66 | 47 | 649 | 0.3654 | 0.4471 | 0.4021 | 6630 |
| 0.3 | 28 | 21 | 57 | 694 | 0.5714 | 0.3294 | 0.4179 | 7155 |
| 0.4 | 23 | 6 | 62 | 709 | 0.7931 | 0.2706 | 0.4035 | 7530 |
| 0.5 | 17 | 1 | 68 | 714 | 0.9444 | 0.2000 | 0.3301 | 8175 |

The cheapest threshold is **0.2** (total cost INR 6,630), so I recorded `RISK_THRESHOLD = 0.2` in `src/predict.py`. One limitation is that this threshold was chosen using the test-set cost table rather than a separate validation fold.

## 7. Regularization and Feature Interpretation

### L2 vs L1 Logistic Regression (`solver="liblinear"`, `alpha=1.0`)

- **L2 (`l1_ratio=0.0`):** 0 out of 40 coefficients are exactly zero.
- **L1 (`l1_ratio=1.0`):** 10 out of 40 coefficients are exactly zero. L1 removed: `delivery_distance_km`, `promised_eta_min`, `actual_delivery_min`, `delay_ratio`, `value_per_item`, `cuisine_category_North Indian`, `payment_mode_Wallet`, `distance_band_3-6km`, `segment_1`, `segment_2`.

### Random Forest OOB Score and Top 10 Features

- **Untuned Random Forest OOB score:** `0.9053`

| Feature | Impurity Importance | Permutation ROC AUC (Mean +/- Std) |
| --- | ---: | ---: |
| `delay_ratio` | 0.1106 | 0.0332 +/- 0.0161 |
| `delay_min` | 0.1013 | 0.0316 +/- 0.0155 |
| `actual_delivery_min` | 0.0849 | 0.0102 +/- 0.0100 |
| `order_value_inr` | 0.0539 | -0.0066 +/- 0.0075 |
| `value_per_item` | 0.0530 | -0.0078 +/- 0.0082 |
| `delivery_distance_km` | 0.0519 | -0.0017 +/- 0.0088 |
| `avg_order_value_inr` | 0.0516 | -0.0010 +/- 0.0114 |
| `customer_tenure_days` | 0.0516 | 0.0053 +/- 0.0068 |
| `restaurant_rating` | 0.0508 | 0.0209 +/- 0.0094 |
| `promised_eta_min` | 0.0458 | -0.0029 +/- 0.0090 |

The top delay and rating features (`delay_ratio`, `delay_min`, `actual_delivery_min`, `restaurant_rating`) make clear business sense because late deliveries and poor restaurants drive refund requests. However, permutation importance on the test set shows that `order_value_inr`, `value_per_item`, `delivery_distance_km`, `avg_order_value_inr`, and `promised_eta_min` have negative or near-zero ROC AUC impact, meaning they carry no real predictive signal beyond what delay already captures.

## 8. Fairness Check (Metro vs Tier-2 at `RISK_THRESHOLD = 0.2`)

| Group | Test Sample Size | Positive Count | Predicted Risky Share | Recall | Precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Metro | 634 | 67 | 0.1120 | 0.4179 | 0.3944 |
| Tier-2 | 166 | 18 | 0.1988 | 0.5556 | 0.3030 |
| **Absolute Gap** | - | - | **0.0868** | **0.1377** | **0.0914** |

Because Tier-2 has only 18 positive test orders, these gaps are indicative only. Tier-2 orders are flagged as risky more often (19.88% vs 11.20%), giving higher recall (0.5556 vs 0.4179) at the cost of lower precision (0.3030 vs 0.3944). A gap of 0.1377 in recall and 0.0868 in predicted risky share is moderate and mostly reflects higher actual delays in Tier-2 cities, though if we wanted to equalize precision or false-positive burden, we could tune separate decision thresholds per city tier on a validation split.
