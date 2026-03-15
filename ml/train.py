import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, roc_auc_score, classification_report
from sklearn.ensemble import IsolationForest
from xgboost import XGBClassifier
import joblib
import os

DB_URL = "postgresql://midas:midas123@localhost:5433/midasdb"
engine = create_engine(DB_URL)

# ── LOAD FEATURES ─────────────────────────────────────────────────────────────
df = pd.read_sql("SELECT * FROM transaction_features", engine)
print(f"Loaded {len(df)} rows")

# ── PREPARE DATA ──────────────────────────────────────────────────────────────
FEATURES = [
    'amount', 'hour_of_day', 'is_odd_hour', 'is_round_number',
    'is_large_amount', 'amount_zscore', 'avg_amount_7d',
    'tx_velocity', 'is_high_velocity'
]

X = df[FEATURES]
y = df['is_fraud']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train: {len(X_train)} | Test: {len(X_test)}")
print(f"Fraud rate in train: {y_train.mean()*100:.1f}%")

# ── XGBOOST ───────────────────────────────────────────────────────────────────
# scale_pos_weight balances the fraud/non-fraud ratio
scale = (y_train == 0).sum() / (y_train == 1).sum()

xgb = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    scale_pos_weight=scale,
    random_state=42,
    eval_metric='logloss',
    verbosity=0,
)
xgb.fit(X_train, y_train)

y_pred_xgb  = xgb.predict(X_test)
y_prob_xgb  = xgb.predict_proba(X_test)[:, 1]

print("\n── XGBoost ──────────────────────────────")
print(classification_report(y_test, y_pred_xgb, target_names=['Legit', 'Fraud']))
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob_xgb):.4f}")

# ── ISOLATION FOREST ──────────────────────────────────────────────────────────
# contamination = expected fraud rate
iso = IsolationForest(
    n_estimators=200,
    contamination=0.10,
    random_state=42,
)
iso.fit(X_train)

# Isolation Forest returns -1 for anomaly, 1 for normal — convert to 0/1
y_pred_iso = (iso.predict(X_test) == -1).astype(int)

print("\n── Isolation Forest ─────────────────────")
print(classification_report(y_test, y_pred_iso, target_names=['Legit', 'Fraud']))
print(f"ROC-AUC: {roc_auc_score(y_test, y_pred_iso):.4f}")

# ── FEATURE IMPORTANCE ────────────────────────────────────────────────────────
importance = pd.Series(xgb.feature_importances_, index=FEATURES)
importance = importance.sort_values(ascending=False)
print("\n── Feature Importance (XGBoost) ─────────")
for feat, score in importance.items():
    bar = '█' * int(score * 50)
    print(f"  {feat:<20} {bar} {score:.4f}")

# ── SAVE MODELS ───────────────────────────────────────────────────────────────
os.makedirs('ml/models', exist_ok=True)
joblib.dump(xgb, 'ml/models/xgboost_fraud.pkl')
joblib.dump(iso, 'ml/models/isolation_forest.pkl')
joblib.dump(FEATURES, 'ml/models/features.pkl')
print("\nModels saved to ml/models/")