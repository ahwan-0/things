import json
import os
from datetime import datetime
import joblib
from sqlalchemy import create_engine
import pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

DB_URL = "postgresql://midas:midas123@localhost:5433/midasdb"
engine  = create_engine(DB_URL)

REGISTRY_PATH = 'ml/models/registry.json'

# ── LOAD OR CREATE REGISTRY ───────────────────────────────────────────────────
def load_registry():
    if os.path.exists(REGISTRY_PATH):
        with open(REGISTRY_PATH) as f:
            return json.load(f)
    return {'models': [], 'active_version': None}

def save_registry(registry):
    with open(REGISTRY_PATH, 'w') as f:
        json.dump(registry, f, indent=2)

# ── REGISTER A MODEL ──────────────────────────────────────────────────────────
def register_model(version, roc_auc, precision, recall, notes=''):
    registry = load_registry()
    
    entry = {
        'version'      : version,
        'trained_at'   : datetime.now().isoformat(),
        'roc_auc'      : round(roc_auc, 4),
        'precision'    : round(precision, 4),
        'recall'       : round(recall, 4),
        'features'     : joblib.load('ml/models/features.pkl'),
        'model_path'   : f'ml/models/xgboost_fraud.pkl',
        'notes'        : notes,
        'status'       : 'active',
    }
    
    # Mark previous versions as archived
    for m in registry['models']:
        m['status'] = 'archived'
    
    registry['models'].append(entry)
    registry['active_version'] = version
    save_registry(registry)
    return entry

# ── EVALUATE CURRENT MODEL ────────────────────────────────────────────────────
def evaluate_current_model():
    features = joblib.load('ml/models/features.pkl')
    xgb      = joblib.load('ml/models/xgboost_fraud.pkl')

    df = pd.read_sql("SELECT * FROM transaction_features", engine)
    X  = df[features]
    y  = df['is_fraud']

    y_prob = xgb.predict_proba(X)[:, 1]
    y_pred = (y_prob > 0.5).astype(int)

    from sklearn.metrics import precision_score, recall_score
    return {
        'roc_auc'  : roc_auc_score(y, y_prob),
        'precision': precision_score(y, y_pred),
        'recall'   : recall_score(y, y_pred),
    }

# ── PRINT REGISTRY ────────────────────────────────────────────────────────────
def print_registry():
    registry = load_registry()
    print(f"\n── Model Registry ───────────────────────────────────")
    print(f"Active version: {registry['active_version']}")
    print(f"{'Version':<10} {'Trained':<25} {'ROC-AUC':>8} {'Precision':>10} {'Recall':>8}  Status")
    print("─" * 75)
    for m in registry['models']:
        trained = m['trained_at'][:19]
        print(f"{m['version']:<10} {trained:<25} {m['roc_auc']:>8} {m['precision']:>10} {m['recall']:>8}  {m['status']}")

# ── MAIN ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("Evaluating current model...")
    metrics = evaluate_current_model()
    print(f"ROC-AUC: {metrics['roc_auc']:.4f} | Precision: {metrics['precision']:.4f} | Recall: {metrics['recall']:.4f}")

    entry = register_model(
        version   = 'v1.0',
        roc_auc   = metrics['roc_auc'],
        precision = metrics['precision'],
        recall    = metrics['recall'],
        notes     = 'Initial model. XGBoost 200 estimators. Heuristic fraud labels. Velocity drift detected in PSI report.',
    )
    print(f"\nRegistered {entry['version']} as active model.")
    print_registry()