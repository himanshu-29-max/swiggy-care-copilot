import os
import pandas as pd


MEMBERSHIP_MAP = {"Basic": 0, "Silver": 1, "Gold": 2}
DISTANCE_BINS = [0.0, 3.0, 6.0, 10.0, 15.0]
DISTANCE_LABELS = ["0-3km", "3-6km", "6-10km", "10-15km"]

NOMINAL_CATEGORIES = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": [
        "Biryani",
        "Chinese",
        "Desserts",
        "Fast Food",
        "North Indian",
        "South Indian",
    ],
    "payment_mode": ["Card", "Cash on Delivery", "UPI", "Wallet"],
    "weather": ["Clear", "Rain"],
}


def build_features(df):
    out = pd.DataFrame(index=df.index)

    out["order_id"] = df["order_id"]
    out["customer_id"] = df["customer_id"]
    if "refund_requested" in df.columns:
        out["refund_requested"] = df["refund_requested"].astype(int)

    order_dt = pd.to_datetime(df["order_date"], format="mixed", dayfirst=True)
    out["order_month"] = order_dt.dt.month
    out["order_dayofweek"] = order_dt.dt.dayofweek
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)

    out["order_hour"] = df["order_hour"]
    out["items_count"] = df["items_count"]
    out["order_value_inr"] = df["order_value_inr"]
    out["delivery_distance_km"] = df["delivery_distance_km"]
    out["promised_eta_min"] = df["promised_eta_min"]
    out["actual_delivery_min"] = df["actual_delivery_min"]
    out["restaurant_rating"] = df["restaurant_rating"]
    out["customer_age"] = df["customer_age"]
    out["customer_tenure_days"] = df["customer_tenure_days"]
    out["orders_last_90d"] = df["orders_last_90d"]
    out["avg_order_value_inr"] = df["avg_order_value_inr"]
    out["is_high_value_order"] = df["is_high_value_order"].astype(int)

    out["delay_min"] = df["actual_delivery_min"] - df["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / df["promised_eta_min"]
    out["value_per_item"] = df["order_value_inr"] / df["items_count"]

    out["distance_band"] = pd.cut(
        df["delivery_distance_km"],
        bins=DISTANCE_BINS,
        labels=DISTANCE_LABELS,
        include_lowest=True,
    ).astype(str)

    out["membership_level_code"] = df["membership_level"].map(MEMBERSHIP_MAP).astype(int)

    # Fix category lists so single-row inference builds the exact same columns as batch.
    for col, cats in NOMINAL_CATEGORIES.items():
        cat_series = pd.Categorical(df[col], categories=cats)
        dummies = pd.get_dummies(cat_series, prefix=col, dtype=int)
        for dcol in dummies.columns:
            out[dcol] = dummies[dcol].values

    return out


if __name__ == "__main__":
    clean_df = pd.read_csv(os.path.join("data", "processed", "orders_clean.csv"))
    feat_df = build_features(clean_df)
    out_path = os.path.join("data", "processed", "orders_features.csv")
    feat_df.to_csv(out_path, index=False)
    print("Features shape:", feat_df.shape)
    print("Missing in features:", int(feat_df.isna().sum().sum()))
    print("Distance band counts:\n", feat_df["distance_band"].value_counts())
    print("Membership code counts:\n", feat_df["membership_level_code"].value_counts().sort_index())
