# Model Registry

| Version | File | Training Data | Model Type | Key Hyperparameters | Test ROC AUC | Test F1 | Date |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| v1 | `models/model_v1.pkl` | `data/processed/orders_model.csv` | Logistic Regression (StandardScaler + LR) | `max_iter=1000, random_state=42` | 0.7919 | 0.3429 (at 0.5) | 2026-12-15 |
| v2 | `models/model_v2.pkl` | `data/processed/orders_model.csv` | Tuned XGBoost Classifier (Champion) | `n_estimators=300, max_depth=2, learning_rate=0.02, subsample=0.7, colsample_bytree=0.7, min_child_weight=3` | 0.7922 | 0.4021 (at 0.2) / 0.3301 (at 0.5) | 2026-12-15 |
