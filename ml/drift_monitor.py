import pandas as pd
import numpy as np
from sqlalchemy import create_engine
import joblib
import json
from datetime import datetime

DB_URL = "postgresql://midas:midas123@localhost:5433/midasdb"
engine = create_engine(DB_URL)

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
features = joblib.load('ml/models/features.pkl')

# Training data = first 70% of transaction_features
train_df = pd.read_sql("SELECT * FROM transaction_features ORDER BY id", engine)
split    = int(len(train_df) * 0.7)
baseline = train_df.iloc[:split]
current  = train_df.iloc[split:]

print(f"Baseline: {len(baseline)} rows | Current: {len(current)} rows")

# ── PSI CALCULATION ───────────────────────────────────────────────────────────
# PSI measures how much a distribution has shifted
# PSI < 0.1  → No drift, model stable
# PSI 0.1-0.2 → Slight drift, monitor closely  
# PSI > 0.2  → Significant drift, retrain model

def calculate_psi(baseline_series, current_series, bins=10):
    min_val = min(baseline_series.min(), current_series.min())
    max_val = max(baseline_series.max(), current_series.max())
    
    breakpoints = np.linspace(min_val, max_val, bins + 1)
    
    baseline_pct = np.histogram(baseline_series, bins=breakpoints)[0] / len(baseline_series)
    current_pct  = np.histogram(current_series,  bins=breakpoints)[0] / len(current_series)
    
    # Avoid division by zero
    baseline_pct = np.where(baseline_pct == 0, 1e-6, baseline_pct)
    current_pct  = np.where(current_pct  == 0, 1e-6, current_pct)
    
    psi = np.sum((current_pct - baseline_pct) * np.log(current_pct / baseline_pct))
    return round(psi, 4)

# ── RUN PSI FOR ALL FEATURES ──────────────────────────────────────────────────
print("\n── PSI Drift Report ─────────────────────────────────")
print(f"{'Feature':<22} {'PSI':>6}  Status")
print("─" * 45)

results = {}
for feat in features:
    psi = calculate_psi(baseline[feat], current[feat])
    if psi < 0.1:
        status = ' STABLE'
    elif psi < 0.2:
        status = '⚠️  MONITOR'
    else:
        status = ' RETRAIN'
    
    results[feat] = {'psi': psi, 'status': status}
    print(f"{feat:<22} {psi:>6}  {status}")

# ── OVERALL VERDICT ───────────────────────────────────────────────────────────
max_psi = max(r['psi'] for r in results.values())
if max_psi < 0.1:
    verdict = 'MODEL STABLE — no retraining needed'
elif max_psi < 0.2:
    verdict = 'MODEL DRIFTING — monitor closely'
else:
    verdict = 'MODEL DRIFTED — retraining recommended'

print(f"\nMax PSI: {max_psi} → {verdict}")

# ── SAVE REPORT ───────────────────────────────────────────────────────────────
report = {
    'timestamp'  : datetime.now().isoformat(),
    'baseline_n' : len(baseline),
    'current_n'  : len(current),
    'features'   : results,
    'max_psi'    : max_psi,
    'verdict'    : verdict,
}

import os
os.makedirs('ml/reports', exist_ok=True)
with open('ml/reports/drift_report.json', 'w') as f:
    json.dump(report, f, indent=2)

print("Report saved to ml/reports/drift_report.json")