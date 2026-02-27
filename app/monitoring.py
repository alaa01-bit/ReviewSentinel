import pandas as pd
import os
from scipy.stats import ks_2samp
import json
import datetime

def generate_drift_report():
    print("Checking for Model Drift (Statistical Analysis)...")
    
    # 1. Load Reference Data (What we trained on)
    reference = pd.read_csv('data/train.csv')
    
    # 2. Load Production Logs (What we saw in the wild)
    if not os.path.exists('data/production_logs.csv'):
        print("Error: No production logs found. Run the simulation first!")
        return
        
    current = pd.read_csv('data/production_logs.csv')
    
    # Calculate Prediction Drift (Target Drift)
    # We compare the distribution of predictions in training vs production
    ref_preds = reference['sentiment']
    cur_preds = current['prediction']
    
    # KS Test: p-value < 0.05 usually means drift
    statistic, p_value = ks_2samp(ref_preds, cur_preds)
    
    report = {
        "drift_detected": bool(p_value < 0.05),
        "p_value": float(p_value),
        "ks_statistic": float(statistic),
        "reference_pos_rate": float(ref_preds.mean()),
        "current_pos_rate": float(cur_preds.mean()),
        "sample_size": len(current),
        "retrain_suggested": bool(p_value < 0.05),
        "last_check": datetime.datetime.now().isoformat()
    }
    
    # Save as JSON for the dashboard/system to read
    os.makedirs('reports', exist_ok=True)
    with open('reports/drift_stats.json', 'w') as f:
        json.dump(report, f, indent=4)
        
    print(f"Drift analysis complete. Result: {'DRIFT DETECTED' if report['drift_detected'] else 'STABLE'}")
    
    if report['drift_detected']:
        print("Triggering Automated Retraining Pipeline...")
        import subprocess
        subprocess.run(["python", "scripts/retrain.py"])
        
    print(f"Stats saved to reports/drift_stats.json")

if __name__ == "__main__":
    generate_drift_report()
