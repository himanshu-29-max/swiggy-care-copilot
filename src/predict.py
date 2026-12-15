import os
import joblib
import pandas as pd

from src.features import build_features
from src.train import prepare_model_matrix


RISK_THRESHOLD = 0.2
HIGH_VALUE_UPPER_FENCE = 705.0

_MODEL_CACHE = {}
_SEG_MAP_CACHE = None


def load_model(version="v2"):
    v = str(version).lower().strip()
    if v in ("v1", "model_v1"):
        path = os.path.join("models", "model_v1.pkl")
    elif v in ("v2", "model_v2"):
        path = os.path.join("models", "model_v2.pkl")
    else:
        raise ValueError(f"Unknown model version: {version}. Use 'v1' or 'v2'.")

    if path not in _MODEL_CACHE:
        _MODEL_CACHE[path] = joblib.load(path)
    return _MODEL_CACHE[path]


def _get_segment_map():
    global _SEG_MAP_CACHE
    if _SEG_MAP_CACHE is None:
        seg_df = pd.read_csv(os.path.join("data", "processed", "customer_segments.csv"))
        _SEG_MAP_CACHE = dict(zip(seg_df["customer_id"], seg_df["segment"]))
    return _SEG_MAP_CACHE


def _build_model_input(df, feature_columns):
    if "is_high_value_order" not in df.columns:
        df = df.copy()
        df["is_high_value_order"] = df["order_value_inr"] > HIGH_VALUE_UPPER_FENCE

    feat_df = build_features(df)
    seg_map = _get_segment_map()

    segments = []
    missing_idx = []
    for i, cid in enumerate(feat_df["customer_id"]):
        if cid in seg_map:
            segments.append(int(seg_map[cid]))
        else:
            segments.append(-1)
            missing_idx.append(i)

    if missing_idx:
        seg_bundle = joblib.load(os.path.join("models", "segmenter.pkl"))
        sub = feat_df.iloc[missing_idx][seg_bundle["feature_cols"]]
        sub_sc = seg_bundle["scaler"].transform(sub)
        preds = seg_bundle["kmeans"].predict(sub_sc)
        for pos, seg_val in zip(missing_idx, preds):
            segments[pos] = int(seg_val)

    feat_df["segment"] = segments
    X = prepare_model_matrix(feat_df)
    return X[feature_columns]


def predict_one(order_dict, version="v2"):
    bundle = load_model(version)
    df = pd.DataFrame([order_dict])
    X = _build_model_input(df, bundle["feature_columns"])
    prob = bundle["model"].predict_proba(X)[0, 1]
    return float(prob)


def predict_batch(input_csv, output_csv, version="v2"):
    bundle = load_model(version)
    df = pd.read_csv(input_csv)
    X = _build_model_input(df, bundle["feature_columns"])
    probs = bundle["model"].predict_proba(X)[:, 1]
    flags = (probs >= RISK_THRESHOLD).astype(int)

    out_df = pd.DataFrame({
        "order_id": df["order_id"],
        "customer_id": df["customer_id"],
        "refund_risk_prob": probs,
        "is_high_risk": flags,
    })
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    out_df.to_csv(output_csv, index=False)
    return probs
