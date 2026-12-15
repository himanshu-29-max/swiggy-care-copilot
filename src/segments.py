import os
import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


SEG_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]


def build_customer_table(orders_df):
    return (
        orders_df.groupby("customer_id")[SEG_COLS]
        .first()
        .reset_index()
    )


def evaluate_k(X_scaled, k_range=range(2, 7)):
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        rows.append({
            "k": k,
            "inertia": round(float(km.inertia_), 2),
            "silhouette": round(float(silhouette_score(X_scaled, labels)), 4),
        })
    return pd.DataFrame(rows)


def run_segmentation(chosen_k=3):
    feat_df = pd.read_csv(os.path.join("data", "processed", "orders_features.csv"))
    cust_df = build_customer_table(feat_df)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(cust_df[SEG_COLS])

    k_table = evaluate_k(X_scaled, range(2, 7))

    final_km = KMeans(n_clusters=chosen_k, random_state=42, n_init=10)
    cust_df["segment"] = final_km.fit_predict(X_scaled)

    cust_seg = cust_df[["customer_id", "segment"]].copy()
    orders_model = feat_df.merge(cust_seg, on="customer_id", how="left")

    cust_profile = (
        cust_df.groupby("segment")
        .agg(
            customers=("customer_id", "count"),
            mean_orders_90d=("orders_last_90d", "mean"),
            mean_aov_inr=("avg_order_value_inr", "mean"),
            mean_tenure_days=("customer_tenure_days", "mean"),
        )
        .reset_index()
    )
    refund_rate = (
        orders_model.groupby("segment")["refund_requested"]
        .mean()
        .mul(100)
        .rename("order_refund_rate_pct")
        .reset_index()
    )
    profile = cust_profile.merge(refund_rate, on="segment")

    os.makedirs("models", exist_ok=True)
    orders_model.to_csv(os.path.join("data", "processed", "orders_model.csv"), index=False)
    cust_seg.to_csv(os.path.join("data", "processed", "customer_segments.csv"), index=False)
    joblib.dump(
        {"scaler": scaler, "kmeans": final_km, "feature_cols": SEG_COLS},
        os.path.join("models", "segmenter.pkl"),
    )

    return cust_df, k_table, profile


if __name__ == "__main__":
    cust_df, k_table, profile = run_segmentation(chosen_k=3)
    print("Customer rows:", len(cust_df))
    print("\nK-Means evaluation (K=2..6):")
    print(k_table.to_string(index=False))
    print("\nSegment profile (K=3):")
    print(profile.round(2).to_string(index=False))
