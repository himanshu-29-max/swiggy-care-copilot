import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.features import DISTANCE_LABELS


SEGMENT_CATEGORIES = [0, 1, 2]


def prepare_model_matrix(df):
    out = df.copy()
    dist_cat = pd.Categorical(out["distance_band"], categories=DISTANCE_LABELS)
    dist_dummies = pd.get_dummies(dist_cat, prefix="distance_band", dtype=int)
    seg_cat = pd.Categorical(out["segment"].astype(int), categories=SEGMENT_CATEGORIES)
    seg_dummies = pd.get_dummies(seg_cat, prefix="segment", dtype=int)

    out = out.drop(columns=["distance_band", "segment"])
    for col in dist_dummies.columns:
        out[col] = dist_dummies[col].values
    for col in seg_dummies.columns:
        out[col] = seg_dummies[col].values

    drop_cols = [c for c in ["order_id", "customer_id", "refund_requested"] if c in out.columns]
    X = out.drop(columns=drop_cols)
    return X


def eval_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
    }


def run_training():
    df = pd.read_csv(os.path.join("data", "processed", "orders_model.csv"))
    X = prepare_model_matrix(df)
    y = df["refund_requested"].astype(int)
    feature_columns = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    print("=== SPLIT COUNTS ===")
    print("Train:", len(y_train), "neg:", int((y_train == 0).sum()), "pos:", int((y_train == 1).sum()), f"rate: {y_train.mean()*100:.3f}%")
    print("Test:", len(y_test), "neg:", int((y_test == 0).sum()), "pos:", int((y_test == 1).sum()), f"rate: {y_test.mean()*100:.3f}%")

    always_zero_acc = accuracy_score(y_test, np.zeros_like(y_test))
    print(f"\nAlways-predict-no-refund accuracy: {always_zero_acc:.4f}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Baseline 1: Logistic Regression (scaler fitted inside pipeline on train only)
    lr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    lr_pipe.fit(X_train, y_train)
    lr_prob_test = lr_pipe.predict_proba(X_test)[:, 1]
    lr_prob_train = lr_pipe.predict_proba(X_train)[:, 1]
    lr_cm = confusion_matrix(y_test, (lr_prob_test >= 0.5).astype(int))
    print("\nLR Confusion Matrix (test, threshold=0.5):")
    print(lr_cm)

    # Baseline 2: Random Forest
    rf_base = RandomForestClassifier(oob_score=True, random_state=42, n_jobs=-1)
    rf_base.fit(X_train, y_train)
    rf_prob_test = rf_base.predict_proba(X_test)[:, 1]
    rf_prob_train = rf_base.predict_proba(X_train)[:, 1]

    # Baseline 3: XGBoost
    xgb_base = XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=-1)
    xgb_base.fit(X_train, y_train)
    xgb_prob_test = xgb_base.predict_proba(X_test)[:, 1]
    xgb_prob_train = xgb_base.predict_proba(X_train)[:, 1]

    baselines = [
        ("Logistic Regression", lr_pipe, lr_prob_train, lr_prob_test),
        ("Random Forest", rf_base, rf_prob_train, rf_prob_test),
        ("XGBoost", xgb_base, xgb_prob_train, xgb_prob_test),
    ]

    print("\n=== BASELINE COMPARISON ===")
    base_rows = []
    for name, est, p_tr, p_te in baselines:
        m = eval_metrics(y_test, p_te, 0.5)
        train_auc = round(float(roc_auc_score(y_train, p_tr)), 4)
        cv_scores = cross_val_score(est, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        cv_mean = round(float(cv_scores.mean()), 4)
        cv_std = round(float(cv_scores.std()), 4)
        base_rows.append({
            "model": name,
            "train_auc": train_auc,
            "cv_auc_mean": cv_mean,
            "cv_auc_std": cv_std,
            "gap": round(train_auc - cv_mean, 4),
            **m,
        })
    base_df = pd.DataFrame(base_rows)
    print(base_df.to_string(index=False))

    best_base_row = base_df.sort_values("cv_auc_mean", ascending=False).iloc[0]
    best_base_name = best_base_row["model"]
    best_base_est = dict((n, e) for n, e, _, _ in baselines)[best_base_name]
    print(f"\nBest untuned baseline (by CV ROC AUC): {best_base_name}")

    # Tuning
    rf_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [4, 6, 8, None],
        "min_samples_leaf": [1, 3, 5],
    }
    gs_rf = GridSearchCV(
        RandomForestClassifier(oob_score=True, random_state=42, n_jobs=-1),
        param_grid=rf_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    gs_rf.fit(X_train, y_train)

    xgb_dist = {
        "n_estimators": [100, 150, 200, 300],
        "max_depth": [2, 3, 4, 5, 6],
        "learning_rate": [0.02, 0.05, 0.1, 0.15],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
        "min_child_weight": [1, 3, 5],
    }
    rs_xgb = RandomizedSearchCV(
        XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=-1),
        param_distributions=xgb_dist,
        n_iter=20,
        cv=cv,
        scoring="roc_auc",
        random_state=42,
        n_jobs=-1,
    )
    rs_xgb.fit(X_train, y_train)

    print("\n=== TUNING SUMMARY ===")
    rf_n_combos = len(gs_rf.cv_results_["params"])
    xgb_n_combos = len(rs_xgb.cv_results_["params"])
    rf_tuned_prob = gs_rf.best_estimator_.predict_proba(X_test)[:, 1]
    xgb_tuned_prob = rs_xgb.best_estimator_.predict_proba(X_test)[:, 1]

    print(f"RF GridSearchCV combos: {rf_n_combos}, best_params: {gs_rf.best_params_}, CV ROC AUC: {gs_rf.best_score_:.4f}")
    print("RF Tuned Test:", eval_metrics(y_test, rf_tuned_prob))
    print(f"XGB RandomizedSearchCV combos: {xgb_n_combos}, best_params: {rs_xgb.best_params_}, CV ROC AUC: {rs_xgb.best_score_:.4f}")
    print("XGB Tuned Test:", eval_metrics(y_test, xgb_tuned_prob))

    if gs_rf.best_score_ >= rs_xgb.best_score_:
        champion_name = "Tuned Random Forest"
        champion = gs_rf.best_estimator_
        champ_prob_test = rf_tuned_prob
        champ_cv = gs_rf.best_score_
        champ_params = gs_rf.best_params_
    else:
        champion_name = "Tuned XGBoost"
        champion = rs_xgb.best_estimator_
        champ_prob_test = xgb_tuned_prob
        champ_cv = rs_xgb.best_score_
        champ_params = rs_xgb.best_params_
    print(f"\nChampion (by CV ROC AUC): {champion_name} (CV={champ_cv:.4f})")

    # Threshold cost table
    print("\n=== THRESHOLD COST TABLE (CHAMPION ON TEST) ===")
    thresh_rows = []
    for t in [0.2, 0.3, 0.4, 0.5]:
        y_pred_t = (champ_prob_test >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred_t).ravel()
        cost = int(fp * 15 + fn * 120)
        thresh_rows.append({
            "threshold": t,
            "TP": int(tp),
            "FP": int(fp),
            "FN": int(fn),
            "TN": int(tn),
            "precision": round(float(precision_score(y_test, y_pred_t, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred_t, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, y_pred_t, zero_division=0)), 4),
            "total_cost_inr": cost,
        })
    thresh_df = pd.DataFrame(thresh_rows)
    print(thresh_df.to_string(index=False))
    cheapest_t = float(thresh_df.sort_values("total_cost_inr").iloc[0]["threshold"])
    print(f"Cheapest threshold: {cheapest_t}")

    # L2 vs L1 regularization (sklearn 1.10 uses l1_ratio=0.0 for L2 and l1_ratio=1.0 for L1)
    scaler_reg = StandardScaler()
    X_train_sc = scaler_reg.fit_transform(X_train)
    lr_l2 = LogisticRegression(l1_ratio=0.0, alpha=1.0, solver="liblinear", max_iter=1000, random_state=42)
    lr_l1 = LogisticRegression(l1_ratio=1.0, alpha=1.0, solver="liblinear", max_iter=1000, random_state=42)
    lr_l2.fit(X_train_sc, y_train)
    lr_l1.fit(X_train_sc, y_train)
    l2_zeros = int((lr_l2.coef_[0] == 0).sum())
    l1_zeros = int((lr_l1.coef_[0] == 0).sum())
    l1_removed = [col for col, w in zip(feature_columns, lr_l1.coef_[0]) if w == 0]
    print("\n=== L2 vs L1 REGULARIZATION (solver=liblinear, C=1.0) ===")
    print(f"L2 exact zeros: {l2_zeros} / {len(feature_columns)}")
    print(f"L1 exact zeros: {l1_zeros} / {len(feature_columns)}")
    print("L1 removed features:", l1_removed)

    # RF OOB + top 10 impurity & permutation importance
    print(f"\n=== RF OOB & TOP 10 IMPORTANCES ===")
    print(f"Untuned RF OOB score: {rf_base.oob_score_:.4f}")
    imp_s = pd.Series(rf_base.feature_importances_, index=feature_columns).sort_values(ascending=False)
    top10_cols = list(imp_s.head(10).index)
    perm = permutation_importance(
        rf_base, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=42, n_jobs=-1
    )
    perm_df = pd.DataFrame({
        "feature": top10_cols,
        "impurity_importance": [round(float(imp_s[c]), 4) for c in top10_cols],
        "perm_roc_auc_mean": [round(float(perm.importances_mean[feature_columns.index(c)]), 4) for c in top10_cols],
        "perm_roc_auc_std": [round(float(perm.importances_std[feature_columns.index(c)]), 4) for c in top10_cols],
    })
    print(perm_df.to_string(index=False))

    # Fairness check on test set at cheapest_t
    print(f"\n=== FAIRNESS CHECK (Metro vs Tier-2 at threshold={cheapest_t}) ===")
    y_pred_fair = (champ_prob_test >= cheapest_t).astype(int)
    for tier_col, label in [("city_tier_Metro", "Metro"), ("city_tier_Tier-2", "Tier-2")]:
        mask = X_test[tier_col].to_numpy() == 1
        yt = y_test.to_numpy()[mask]
        yp = y_pred_fair[mask]
        print(
            f"{label}: n={int(mask.sum())}, positives={int(yt.sum())}, "
            f"pred_risky_rate={yp.mean():.4f}, "
            f"recall={recall_score(yt, yp, zero_division=0):.4f}, "
            f"precision={precision_score(yt, yp, zero_division=0):.4f}"
        )

    # Save v1 (best untuned baseline) and v2 (champion)
    os.makedirs("models", exist_ok=True)
    joblib.dump(
        {"model": best_base_est, "feature_columns": feature_columns, "name": best_base_name},
        os.path.join("models", "model_v1.pkl"),
    )
    joblib.dump(
        {"model": champion, "feature_columns": feature_columns, "name": champion_name, "params": champ_params},
        os.path.join("models", "model_v2.pkl"),
    )
    print("\nSaved models/model_v1.pkl and models/model_v2.pkl")


if __name__ == "__main__":
    run_training()
