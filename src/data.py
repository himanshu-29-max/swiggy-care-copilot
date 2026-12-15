import os
import pandas as pd


def read_orders(path="data/raw/orders.csv"):
    return pd.read_csv(path)


def read_tickets(path="data/raw/tickets.csv"):
    return pd.read_csv(path)


def audit_orders(df):
    return {
        "shape": df.shape,
        "dtypes": df.dtypes,
        "missing": df.isna().sum(),
        "duplicates": int(df.duplicated().sum()),
        "describe": df.select_dtypes(include="number").describe(),
    }


def clean_orders(df):
    cleaned = df.drop_duplicates(keep="first").copy()
    cleaned["order_date"] = pd.to_datetime(cleaned["order_date"], format="%d-%m-%Y")

    # Median is less sensitive to skewed ratings and extreme ages than the mean.
    cleaned["restaurant_rating"] = cleaned["restaurant_rating"].fillna(
        cleaned["restaurant_rating"].median()
    )
    cleaned["customer_age"] = cleaned["customer_age"].fillna(
        cleaned["customer_age"].median()
    )

    q1 = cleaned["order_value_inr"].quantile(0.25)
    q3 = cleaned["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    cleaned["is_high_value_order"] = (
        (cleaned["order_value_inr"] < lower_fence)
        | (cleaned["order_value_inr"] > upper_fence)
    )
    return cleaned.reset_index(drop=True)


def compute_eda(df):
    cols = [
        "order_value_inr",
        "delivery_distance_km",
        "actual_delivery_min",
        "restaurant_rating",
    ]
    five_num = {}
    outliers = {}
    for col in cols:
        s = df[col].dropna()
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        lf = q1 - 1.5 * iqr
        uf = q3 + 1.5 * iqr
        five_num[col] = {
            "min": float(s.min()),
            "q1": float(q1),
            "median": float(s.median()),
            "q3": float(q3),
            "max": float(s.max()),
            "skew": float(s.skew()),
        }
        outliers[col] = {
            "lower_fence": float(lf),
            "upper_fence": float(uf),
            "count": int(((s < lf) | (s > uf)).sum()),
        }

    num_df = df.select_dtypes(include="number")
    corr = num_df.corr(numeric_only=True)["refund_requested"].drop("refund_requested")
    corr_sorted = corr.reindex(corr.abs().sort_values(ascending=False).index)

    refund_by_tier = (df.groupby("city_tier")["refund_requested"].mean() * 100).round(3)
    refund_by_pay = (df.groupby("payment_mode")["refund_requested"].mean() * 100).round(3)
    refund_by_weather = (df.groupby("weather")["refund_requested"].mean() * 100).round(3)

    return {
        "five_num": five_num,
        "outliers": outliers,
        "corr_sorted": corr_sorted,
        "refund_by_tier": refund_by_tier,
        "refund_by_pay": refund_by_pay,
        "refund_by_weather": refund_by_weather,
    }


if __name__ == "__main__":
    raw_df = read_orders()
    audit = audit_orders(raw_df)
    print("Raw shape:", audit["shape"])
    print("Duplicates:", audit["duplicates"])
    print("Missing:\n", audit["missing"][audit["missing"] > 0])
    print("Describe:\n", audit["describe"].round(2).T[["count", "mean", "std", "min", "50%", "max"]])

    cleaned_df = clean_orders(raw_df)
    os.makedirs(os.path.join("data", "processed"), exist_ok=True)
    out_path = os.path.join("data", "processed", "orders_clean.csv")
    cleaned_df.to_csv(out_path, index=False)
    print("\nCleaned shape:", cleaned_df.shape)
    print("Remaining missing:", int(cleaned_df.isna().sum().sum()))
    print("Unique order_id:", cleaned_df["order_id"].nunique())
    print("High-value orders flagged:", int(cleaned_df["is_high_value_order"].sum()))
    print("Medians used -> rating:", cleaned_df["restaurant_rating"].median(), "age:", cleaned_df["customer_age"].median())

    # EDA on unique orders (raw deduplicated, before/with cleaning)
    eda = compute_eda(cleaned_df)
    print("\nFive-number summary:")
    for k, v in eda["five_num"].items():
        print(k, v)
    print("\nOutliers (1.5xIQR):")
    for k, v in eda["outliers"].items():
        print(k, v)
    print("\nCorrelation with refund_requested:")
    print(eda["corr_sorted"].round(4))
    print("\nRefund rate by city_tier (%):\n", eda["refund_by_tier"])
    print("\nRefund rate by payment_mode (%):\n", eda["refund_by_pay"])
    print("\nRefund rate by weather (%):\n", eda["refund_by_weather"])
