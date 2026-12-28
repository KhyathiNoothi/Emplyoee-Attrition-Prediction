"""Unit tests for explainability grouping and automated drift monitoring."""

import numpy as np
import pandas as pd

from backend.config import BASELINE_STATS
from backend.database import init_db, save_prediction, update_actual_outcome
from backend.explainability import ModelExplainer, classify_risk_tier, map_encoded_to_base_feature
from backend.monitoring import compute_monitoring_report


class DummyBoosterModel:
    def __init__(self, cols):
        self.feature_importances_ = np.full(len(cols), 1.0 / len(cols))


def test_map_encoded_to_base_feature():
    nominals = ["Department", "JobRole"]
    assert map_encoded_to_base_feature("JobRole_Sales Executive", nominals) == "JobRole"
    assert map_encoded_to_base_feature("Department_Sales", nominals) == "Department"
    assert map_encoded_to_base_feature("MonthlyIncome", nominals) == "MonthlyIncome"


def test_classify_risk_tier():
    assert classify_risk_tier(0.20, 0.41) == "Low"
    assert classify_risk_tier(0.45, 0.41) == "Medium"
    assert classify_risk_tier(0.75, 0.41) == "High"


def test_global_importance_groups_one_hot_columns():
    cols = ["OverTime", "MonthlyIncome", "Department_Sales", "Department_Human Resources"]
    explainer = ModelExplainer(DummyBoosterModel(cols), cols, ["Department"])
    info = explainer.get_global_importance(metric="gain")

    grouped_names = [item["feature"] for item in info["grouped"]]
    assert "Department" in grouped_names
    dept_entry = next(item for item in info["grouped"] if item["feature"] == "Department")
    # Two equally weighted Department columns sum to 50% share
    assert abs(dept_entry["pct"] - 50.0) < 0.01


def test_explain_instance_produces_personalized_summary_and_actions():
    cols = ["OverTime", "MonthlyIncome", "WorkLifeBalance"]
    explainer = ModelExplainer(DummyBoosterModel(cols), cols, [])
    df = pd.DataFrame([{"OverTime": 1.0, "MonthlyIncome": 2500.0, "WorkLifeBalance": 1.0}])
    raw = {"OverTime": "Yes", "MonthlyIncome": 2500, "WorkLifeBalance": 1}

    exp = explainer.explain_instance(df, raw, probability=0.78, threshold=0.41)
    assert "high attrition risk" in exp["summary"].lower()
    assert len(exp["recommendations"]) >= 1


def test_monitoring_detects_drift_and_computes_confusion_matrix(tmp_path):
    db_path = str(tmp_path / "monitor.db")
    init_db(db_path)

    for i in range(6):
        pred_id = save_prediction(
            db_path=db_path,
            employee_ref=f"EMP-{i}",
            employee_name=f"Emp {i}",
            input_data={
                "Department": "Sales",
                "JobRole": "Sales Representative",
                "OverTime": "Yes",
                "MonthlyIncome": 25000.0,  # Far above baseline mean (~6503) to trigger drift
                "TotalWorkingYears": 10,
                "YearsWithCurrManager": 2,
                "YearsInCurrentRole": 2,
                "WorkLifeBalance": 2,
                "JobLevel": 2,
                "StockOptionLevel": 0,
                "NumCompaniesWorked": 3,
            },
            result={
                "probability": 0.72,
                "prediction": 1,
                "risk_tier": "High",
                "label": "Likely to Leave",
                "explanation": {"top_risk_factors": [{"label": "Overtime"}]},
            },
            latency_ms=12.5,
            is_sample=False,
        )
        update_actual_outcome(db_path, pred_id, "Left" if i < 4 else "Stayed")

    report = compute_monitoring_report(db_path, threshold=0.41, baseline_stats=BASELINE_STATS)
    assert report["status"] == "alert"
    assert report["total_predictions"] == 6
    assert report["feedback_metrics"]["confusion_matrix"] == {"tp": 4, "fp": 2, "tn": 0, "fn": 0}
    assert any("drift" in a["title"].lower() or "shift" in a["title"].lower() for a in report["alerts"])
