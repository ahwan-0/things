import pandas as pd
import numpy as np
import shap
import joblib
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from sqlalchemy import create_engine
import os

DB_URL = "postgresql://midas:midas123@localhost:5433/midasdb"
engine = create_engine(DB_URL)

# ── LOAD ──────────────────────────────────────────────────────────────────────
features = joblib.load('ml/models/features.pkl')
xgb      = joblib.load('ml/models/xgboost_fraud.pkl')

df = pd.read_sql("SELECT * FROM transaction_features", engine)
X  = df[features]
y  = df['is_fraud']

print(f"Loaded {len(df)} rows | Fraud rate: {y.mean()*100:.1f}%")

# ── SHAP VALUES ───────────────────────────────────────────────────────────────
explainer   = shap.TreeExplainer(xgb)
shap_values = explainer.shap_values(X)

os.makedirs('notebooks/output', exist_ok=True)

# ── PLOT 1: Feature Importance (SHAP) ─────────────────────────────────────────
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X, plot_type='bar', show=False)
plt.title('SHAP Feature Importance', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('notebooks/output/shap_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved shap_importance.png")

# ── PLOT 2: SHAP Beeswarm ─────────────────────────────────────────────────────
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X, show=False)
plt.title('SHAP Beeswarm Plot', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('notebooks/output/shap_beeswarm.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved shap_beeswarm.png")

# ── PLOT 3: Feature Importance (XGBoost native) ───────────────────────────────
importance = pd.Series(xgb.feature_importances_, index=features).sort_values(ascending=True)
plt.figure(figsize=(10, 5))
importance.plot(kind='barh', color='#C9A84C', edgecolor='#7A6030')
plt.title('XGBoost Native Feature Importance', fontsize=14, fontweight='bold')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('notebooks/output/feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved feature_importance.png")

# ── MODEL CARD REPORT ─────────────────────────────────────────────────────────
import json
from datetime import datetime

registry_path = 'ml/models/registry.json'
with open(registry_path) as f:
    registry = json.load(f)
active = next(m for m in registry['models'] if m['status'] == 'active')

html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Midas Extended — Model Card</title>
    <style>
        body {{ font-family: 'JetBrains Mono', monospace; background: #080A0E; color: #E8E0CC; padding: 4rem 8vw; }}
        h1 {{ color: #C9A84C; font-size: 2.5rem; margin-bottom: 0.5rem; }}
        h2 {{ color: #C9A84C; font-size: 1.2rem; letter-spacing: 0.15em; margin-top: 3rem; border-bottom: 1px solid rgba(201,168,76,0.2); padding-bottom: 0.5rem; }}
        .kpi-row {{ display: flex; gap: 2rem; margin: 1.5rem 0; }}
        .kpi {{ background: #0E1118; border: 1px solid rgba(201,168,76,0.15); padding: 1.5rem 2rem; text-align: center; }}
        .kpi-value {{ font-size: 2rem; color: #F0C040; display: block; }}
        .kpi-label {{ font-size: 0.65rem; letter-spacing: 0.2em; color: #8A8070; }}
        p {{ color: #8A8070; line-height: 1.8; }}
        img {{ width: 100%; border: 1px solid rgba(201,168,76,0.15); margin: 1rem 0; }}
        .tag {{ display: inline-block; border: 1px solid rgba(201,168,76,0.4); color: #C9A84C; padding: 3px 10px; font-size: 0.65rem; letter-spacing: 0.1em; margin-right: 8px; }}
        table {{ width: 100%; border-collapse: collapse; margin: 1rem 0; }}
        th {{ text-align: left; color: #C9A84C; font-size: 0.65rem; letter-spacing: 0.15em; padding: 8px; border-bottom: 1px solid rgba(201,168,76,0.2); }}
        td {{ padding: 8px; color: #8A8070; font-size: 0.85rem; border-bottom: 1px solid rgba(201,168,76,0.08); }}
    </style>
</head>
<body>
    <h1>Model Card</h1>
    <p>Midas Extended — Fraud Detection Model | Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>

    <h2>// MODEL OVERVIEW</h2>
    <div class="kpi-row">
        <div class="kpi"><span class="kpi-value">{active['version']}</span><span class="kpi-label">Version</span></div>
        <div class="kpi"><span class="kpi-value">{active['roc_auc']}</span><span class="kpi-label">ROC-AUC</span></div>
        <div class="kpi"><span class="kpi-value">{active['precision']}</span><span class="kpi-label">Precision</span></div>
        <div class="kpi"><span class="kpi-value">{active['recall']}</span><span class="kpi-label">Recall</span></div>
    </div>
    <span class="tag">XGBoost</span>
    <span class="tag">200 Estimators</span>
    <span class="tag">Heuristic Labels</span>
    <span class="tag">9 Features</span>

    <h2>// INTENDED USE</h2>
    <p>Real-time fraud scoring for financial transactions. Each transaction is scored 0.0 to 1.0. Transactions above 0.7 are flagged as fraudulent and logged for review.</p>

    <h2>// FEATURES</h2>
    <table>
        <tr><th>Feature</th><th>Description</th></tr>
        <tr><td>amount</td><td>Transaction amount in USD</td></tr>
        <tr><td>hour_of_day</td><td>Hour when transaction occurred (0-23)</td></tr>
        <tr><td>is_odd_hour</td><td>1 if transaction occurred between 2am and 4am</td></tr>
        <tr><td>is_round_number</td><td>1 if amount is a round number (money laundering signal)</td></tr>
        <tr><td>is_large_amount</td><td>1 if amount exceeds $450</td></tr>
        <tr><td>amount_zscore</td><td>Standard deviations from mean transaction amount</td></tr>
        <tr><td>avg_amount_7d</td><td>Sender rolling 7-transaction average amount</td></tr>
        <tr><td>tx_velocity</td><td>Cumulative transaction count per sender</td></tr>
        <tr><td>is_high_velocity</td><td>1 if sender has more than 4 transactions</td></tr>
    </table>

    <h2>// SHAP FEATURE IMPORTANCE</h2>
    <p>SHAP (SHapley Additive exPlanations) shows which features drive fraud predictions most strongly.</p>
    <img src="shap_importance.png" alt="SHAP Feature Importance">

    <h2>// SHAP BEESWARM</h2>
    <p>Each point is one transaction. Red = high feature value, blue = low. Points to the right increase fraud probability.</p>
    <img src="shap_beeswarm.png" alt="SHAP Beeswarm">

    <h2>// XGBOOST NATIVE IMPORTANCE</h2>
    <img src="feature_importance.png" alt="Feature Importance">

    <h2>// KNOWN LIMITATIONS</h2>
    <p>1. Fraud labels are heuristic-generated, not from real fraud reports. Model performance will differ on real-world data.</p>
    <p>2. tx_velocity feature shows PSI drift of 17.05 — velocity windows should be reset periodically.</p>
    <p>3. ROC-AUC of 1.0 indicates label leakage — features directly encode the labeling rules.</p>

    <h2>// DRIFT REPORT</h2>
    <p>PSI monitoring shows tx_velocity and is_high_velocity have drifted significantly. All amount-based features remain stable. Recommend resetting velocity windows every 24 hours.</p>
</body>
</html>
"""

with open('notebooks/output/model_card.html', 'w') as f:
    f.write(html)
print("Model card saved to notebooks/output/model_card.html")