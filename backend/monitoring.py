"""Automated model monitoring, drift detection, and live evaluation metrics."""

import json
import math
from collections import defaultdict
from typing import Any, Dict, List, Optional

try:
    from .config import BASELINE_STATS, FEATURE_LABELS
    from .database import get_connection
except ImportError:
    from config import BASELINE_STATS, FEATURE_LABELS
    from database import get_connection


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def compute_monitoring_report(
    db_path: str,
    threshold: float,
    baseline_stats: Optional[Dict[str, Any]] = None,
    include_samples: bool = True,
) -> Dict[str, Any]:
    """Compute prediction telemetry, input drift checks, alerts, and feedback metrics."""
    baseline = baseline_stats or BASELINE_STATS
    conn = get_connection(db_path)
    try:
        where = "" if include_samples else "WHERE is_sample = 0"
        rows = conn.execute(
            f"""
            SELECT probability, prediction, risk_tier, overtime, latency_ms,
                   input_json, actual_outcome, is_sample, created_at
            FROM predictions
            {where}
            ORDER BY id ASC
            """
        ).fetchall()
    finally:
        conn.close()

    total = len(rows)
    live_count = sum(1 for r in rows if not r["is_sample"])
    sample_count = total - live_count

    if total == 0:
        return {
            "status": "healthy",
            "total_predictions": 0,
            "live_predictions": 0,
            "sample_predictions": 0,
            "threshold": round(float(threshold), 4),
            "avg_probability": 0.0,
            "predicted_leave_rate": 0.0,
            "baseline_leave_rate": baseline["expected_predicted_leave_rate"],
            "overtime_rate": 0.0,
            "baseline_overtime_rate": baseline["overtime_rate"],
            "avg_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "probability_bins": [],
            "daily_volume": [],
            "feature_drift": [],
            "alerts": [
                {
                    "severity": "info",
                    "title": "Awaiting predictions",
                    "message": "Run predictions or upload a batch CSV to activate drift monitoring.",
                }
            ],
            "feedback_metrics": None,
            "baseline_info": {
                "dataset_name": baseline["dataset_name"],
                "dataset_rows": baseline["dataset_rows"],
                "positive_rate": baseline["positive_rate"],
                "model_metrics": baseline["model_metrics"],
            },
        }

    probs = [float(r["probability"]) for r in rows]
    preds = [int(r["prediction"]) for r in rows]
    latencies = [float(r["latency_ms"] or 0.0) for r in rows]
    overtime_yes = sum(1 for r in rows if r["overtime"] == "Yes")

    avg_prob = sum(probs) / total
    leave_rate = sum(preds) / total
    overtime_rate = overtime_yes / total
    avg_latency = sum(latencies) / total
    p95_latency = _percentile(latencies, 95)

    # Probability histogram (5 bins across 0..1)
    bin_edges = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]
    prob_bins = []
    for low, high in bin_edges:
        label = f"{int(low * 100)}–{min(int(high * 100), 100)}%"
        count = sum(1 for p in probs if low <= p < high)
        prob_bins.append({"range": label, "count": count})

    # Daily volume & avg risk
    daily_map: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        day = str(r["created_at"])[:10]
        daily_map[day].append(float(r["probability"]))
    daily_volume = [
        {
            "date": day,
            "count": len(vals),
            "avg_risk": round(sum(vals) / len(vals), 4),
        }
        for day, vals in sorted(daily_map.items())[-14:]
    ]

    # Feature input drift (standardized mean shift vs. IBM HR baseline)
    numeric_values: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        try:
            payload = json.loads(r["input_json"])
        except (TypeError, ValueError):
            continue
        for feat in baseline["numeric_features"]:
            if feat in payload and payload[feat] is not None:
                try:
                    numeric_values[feat].append(float(payload[feat]))
                except (TypeError, ValueError):
                    pass

    feature_drift = []
    alerts: List[Dict[str, str]] = []

    for feat, stats in baseline["numeric_features"].items():
        vals = numeric_values.get(feat, [])
        if not vals:
            continue
        live_mean = sum(vals) / len(vals)
        base_mean = float(stats["mean"])
        base_std = float(stats["std"]) or 1.0
        z_shift = (live_mean - base_mean) / base_std
        abs_z = abs(z_shift)

        if abs_z >= 0.85:
            drift_status = "alert"
        elif abs_z >= 0.50:
            drift_status = "watch"
        else:
            drift_status = "stable"

        feature_drift.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS.get(feat, feat),
                "baseline_mean": round(base_mean, 2),
                "live_mean": round(live_mean, 2),
                "z_shift": round(z_shift, 2),
                "status": drift_status,
                "count": len(vals),
            }
        )

    feature_drift.sort(key=lambda d: abs(d["z_shift"]), reverse=True)

    # Alert generation
    leave_delta = leave_rate - baseline["expected_predicted_leave_rate"]
    if total >= 5 and abs(leave_delta) >= 0.18:
        alerts.append(
            {
                "severity": "alert",
                "title": "Predicted attrition rate shift",
                "message": (
                    f"Current leave rate is {leave_rate * 100:.1f}% vs. {baseline['expected_predicted_leave_rate'] * 100:.1f}% "
                    f"baseline ({leave_delta * 100:+.1f} pp). Review incoming cohort mix or recalibrate threshold."
                ),
            }
        )
    elif total >= 5 and abs(leave_delta) >= 0.10:
        alerts.append(
            {
                "severity": "watch",
                "title": "Moderate risk-rate fluctuation",
                "message": (
                    f"Predicted leave rate ({leave_rate * 100:.1f}%) differs by {leave_delta * 100:+.1f} pp "
                    "from the historical baseline."
                ),
            }
        )

    drifted = [d for d in feature_drift if d["status"] == "alert"]
    if drifted:
        names = ", ".join(d["label"] for d in drifted[:3])
        alerts.append(
            {
                "severity": "alert",
                "title": "Input feature distribution drift",
                "message": f"Significant mean shift detected in: {names}. Consider retraining on newer HR data.",
            }
        )

    ot_delta = overtime_rate - baseline["overtime_rate"]
    if total >= 5 and abs(ot_delta) >= 0.15:
        alerts.append(
            {
                "severity": "watch",
                "title": "Overtime rate shift",
                "message": (
                    f"Overtime frequency is {overtime_rate * 100:.1f}% vs. {baseline['overtime_rate'] * 100:.1f}% baseline."
                ),
            }
        )

    if sample_count > 0 and live_count == 0:
        alerts.append(
            {
                "severity": "info",
                "title": "Showing demo cohort telemetry",
                "message": (
                    f"Monitoring currently reflects {sample_count} labeled demo records. "
                    "Submit live predictions or clear demo data in Admin for production metrics."
                ),
            }
        )

    if not any(a["severity"] in ("alert", "watch") for a in alerts):
        alerts.insert(
            0,
            {
                "severity": "healthy",
                "title": "Model operating within expected bounds",
                "message": "No critical drift or latency anomalies detected across monitored features.",
            },
        )

    # Feedback loop metrics (when actual outcomes are recorded)
    labeled = [r for r in rows if r["actual_outcome"] in ("Left", "Stayed")]
    feedback_metrics = None
    if labeled:
        tp = sum(1 for r in labeled if r["prediction"] == 1 and r["actual_outcome"] == "Left")
        fp = sum(1 for r in labeled if r["prediction"] == 1 and r["actual_outcome"] == "Stayed")
        tn = sum(1 for r in labeled if r["prediction"] == 0 and r["actual_outcome"] == "Stayed")
        fn = sum(1 for r in labeled if r["prediction"] == 0 and r["actual_outcome"] == "Left")
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        accuracy = (tp + tn) / len(labeled)
        feedback_metrics = {
            "labeled_count": len(labeled),
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        }

    # Overall status
    if any(a["severity"] == "alert" for a in alerts):
        overall = "alert"
    elif any(a["severity"] == "watch" for a in alerts):
        overall = "watch"
    else:
        overall = "healthy"

    return {
        "status": overall,
        "total_predictions": total,
        "live_predictions": live_count,
        "sample_predictions": sample_count,
        "threshold": round(float(threshold), 4),
        "avg_probability": round(avg_prob, 4),
        "predicted_leave_rate": round(leave_rate, 4),
        "baseline_leave_rate": baseline["expected_predicted_leave_rate"],
        "overtime_rate": round(overtime_rate, 4),
        "baseline_overtime_rate": baseline["overtime_rate"],
        "avg_latency_ms": round(avg_latency, 2),
        "p95_latency_ms": round(p95_latency, 2),
        "probability_bins": prob_bins,
        "daily_volume": daily_volume,
        "feature_drift": feature_drift[:10],
        "alerts": alerts,
        "feedback_metrics": feedback_metrics,
        "baseline_info": {
            "dataset_name": baseline["dataset_name"],
            "dataset_rows": baseline["dataset_rows"],
            "positive_rate": baseline["positive_rate"],
            "model_metrics": baseline["model_metrics"],
        },
    }
