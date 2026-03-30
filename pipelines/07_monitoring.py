from __future__ import annotations

import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import snowflake.snowpark.functions as F

from utils.config_loader import load_config, fq
from utils.connection import get_session, configure_session


def compute_psi(baseline: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    min_val = min(baseline.min(), current.min())
    max_val = max(baseline.max(), current.max())
    edges = np.linspace(min_val, max_val, bins + 1)
    edges[0] = -np.inf
    edges[-1] = np.inf

    baseline_counts = np.histogram(baseline, bins=edges)[0].astype(float)
    current_counts = np.histogram(current, bins=edges)[0].astype(float)

    baseline_pct = baseline_counts / baseline_counts.sum()
    current_pct = current_counts / current_counts.sum()

    baseline_pct = np.clip(baseline_pct, 1e-6, None)
    current_pct = np.clip(current_pct, 1e-6, None)

    psi = np.sum((current_pct - baseline_pct) * np.log(current_pct / baseline_pct))
    return float(psi)


def run(session=None, cfg=None):
    if cfg is None:
        cfg = load_config()
    if session is None:
        session = get_session()
    session = configure_session(session, cfg)

    db = cfg["snowflake"]["database"]
    inf_schema = cfg["schemas"]["inference"]
    hist_table = cfg["inference"]["history_table"]
    drift_table = cfg["inference"]["drift_table"]
    thresholds = cfg["monitoring"]["drift_thresholds"]

    full_hist = fq(db, inf_schema, hist_table)
    hist_df = session.table(full_hist)

    timestamps = hist_df.select(
        F.col("PREDICTION_TIMESTAMP")
    ).distinct().sort(F.col("PREDICTION_TIMESTAMP")).to_pandas()

    if len(timestamps) < 2:
        print("Need at least 2 prediction runs for drift monitoring. Skipping.")
        return False

    baseline_ts = timestamps.iloc[0]["PREDICTION_TIMESTAMP"]
    current_ts = timestamps.iloc[-1]["PREDICTION_TIMESTAMP"]
    print(f"Baseline run: {baseline_ts}")
    print(f"Current run:  {current_ts}")

    baseline_preds = (
        hist_df.filter(F.col("PREDICTION_TIMESTAMP") == baseline_ts)
        .select("PREDICTED_VALUE")
        .to_pandas()["PREDICTED_VALUE"]
        .values.astype(float)
    )
    current_preds = (
        hist_df.filter(F.col("PREDICTION_TIMESTAMP") == current_ts)
        .select("PREDICTED_VALUE")
        .to_pandas()["PREDICTED_VALUE"]
        .values.astype(float)
    )

    psi_score = compute_psi(baseline_preds, current_preds)

    from scipy.stats import ks_2samp
    ks_stat, ks_pval = ks_2samp(baseline_preds, current_preds)

    baseline_mean = float(np.mean(baseline_preds))
    current_mean = float(np.mean(current_preds))
    baseline_std = float(np.std(baseline_preds))
    current_std = float(np.std(current_preds))

    drift_detected = (psi_score > thresholds["psi"]) or (ks_pval < thresholds["ks_p_value"])

    now = datetime.utcnow().isoformat()
    result = pd.DataFrame([{
        "RUN_TIMESTAMP": now,
        "BASELINE_RUN_TIMESTAMP": str(baseline_ts),
        "CURRENT_RUN_TIMESTAMP": str(current_ts),
        "PSI_SCORE": psi_score,
        "KS_STATISTIC": float(ks_stat),
        "KS_P_VALUE": float(ks_pval),
        "BASELINE_MEAN": baseline_mean,
        "CURRENT_MEAN": current_mean,
        "MEAN_SHIFT": abs(current_mean - baseline_mean),
        "BASELINE_STD": baseline_std,
        "CURRENT_STD": current_std,
        "STD_SHIFT": abs(current_std - baseline_std),
        "DRIFT_DETECTED": drift_detected,
    }])

    full_drift = fq(db, inf_schema, drift_table)
    print(f"\nWriting drift results to {full_drift} ...")
    session.create_dataframe(result).write.mode("append").save_as_table(full_drift)

    print(f"\n{'='*50}")
    print(f"DRIFT MONITORING SUMMARY")
    print(f"{'='*50}")
    print(f"  PSI Score:     {psi_score:.6f} (threshold: {thresholds['psi']})")
    print(f"  KS Statistic:  {ks_stat:.6f}")
    print(f"  KS p-value:    {ks_pval:.6f} (threshold: {thresholds['ks_p_value']})")
    print(f"  Baseline Mean: {baseline_mean:.2f}")
    print(f"  Current Mean:  {current_mean:.2f}")
    print(f"  Mean Shift:    {abs(current_mean - baseline_mean):.2f}")
    print(f"  Drift Detected: {'YES' if drift_detected else 'NO'}")
    print(f"{'='*50}")

    if drift_detected:
        print("\n  ALERT: Prediction drift detected! Consider retraining.")

    print("\nMonitoring complete.")
    return True


if __name__ == "__main__":
    run()
