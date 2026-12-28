"""Explainable AI utilities using TreeSHAP with personalized narratives."""

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from .config import FEATURE_LABELS, RETENTION_PLAYBOOK
except ImportError:
    from config import FEATURE_LABELS, RETENTION_PLAYBOOK

try:
    import shap  # type: ignore

    HAS_SHAP = True
except Exception:  # pragma: no cover - optional heavy dependency
    shap = None
    HAS_SHAP = False

try:
    import xgboost as xgb  # type: ignore

    HAS_XGB = True
except Exception:  # pragma: no cover
    xgb = None
    HAS_XGB = False


def _sigmoid(x: float) -> float:
    x = max(min(float(x), 30.0), -30.0)
    return 1.0 / (1.0 + math.exp(-x))


def map_encoded_to_base_feature(col_name: str, nominal_cols: List[str]) -> str:
    """Collapse one-hot encoded columns back to their base HR attribute name."""
    for nom in nominal_cols:
        prefix = f"{nom}_"
        if col_name.startswith(prefix):
            return nom
    return col_name


def format_feature_value(base_feature: str, raw_data: Dict[str, Any]) -> str:
    val = raw_data.get(base_feature)
    if val is None:
        return "N/A"
    if base_feature == "MonthlyIncome":
        try:
            return f"${float(val):,.0f}"
        except (TypeError, ValueError):
            return str(val)
    if base_feature in ("WorkLifeBalance", "JobSatisfaction", "EnvironmentSatisfaction", "RelationshipSatisfaction", "JobInvolvement"):
        return f"{val}/4"
    if base_feature == "JobLevel":
        return f"Level {val}/5"
    if base_feature == "StockOptionLevel":
        return f"Level {val}/3"
    if base_feature in ("TotalWorkingYears", "YearsWithCurrManager", "YearsInCurrentRole", "YearsAtCompany", "YearsSinceLastPromotion"):
        return f"{val} yrs"
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    return str(val)


def classify_risk_tier(probability: float, threshold: float) -> str:
    """Map predicted probability into Low / Medium / High risk tiers."""
    if probability >= max(threshold + 0.14, 0.55):
        return "High"
    if probability >= threshold:
        return "Medium"
    return "Low"


class ModelExplainer:
    """Computes exact TreeSHAP local explanations and global feature importance."""

    def __init__(self, model: Any, model_columns: List[str], nominal_cols: List[str]):
        self.model = model
        self.model_columns = list(model_columns)
        self.nominal_cols = list(nominal_cols)
        self._shap_explainer = None
        self.engine = self._init_engine()

    def _init_engine(self) -> str:
        if HAS_SHAP:
            try:
                self._shap_explainer = shap.TreeExplainer(self.model)
                return "shap.TreeExplainer"
            except Exception:
                self._shap_explainer = None
        if HAS_XGB and hasattr(self.model, "get_booster"):
            return "xgboost.pred_contribs (TreeSHAP)"
        return "feature_importance_fallback"

    def _compute_raw_shap(self, df_encoded: pd.DataFrame) -> Tuple[np.ndarray, float]:
        """Return per-column SHAP contributions (in log-odds) and expected base value."""
        if self._shap_explainer is not None:
            values = self._shap_explainer.shap_values(df_encoded)
            expected = self._shap_explainer.expected_value
            if isinstance(values, list):
                # Binary classifier returning [class_0, class_1]
                arr = np.asarray(values[1][0], dtype=float)
                base_val = float(expected[1]) if isinstance(expected, (list, np.ndarray)) else float(expected)
            else:
                arr = np.asarray(values, dtype=float)
                if arr.ndim == 3:
                    arr = arr[0, :, 1]
                    base_val = float(np.asarray(expected).ravel()[-1])
                else:
                    arr = arr[0]
                    base_val = float(np.asarray(expected).ravel()[0])
            return arr, base_val

        if HAS_XGB and hasattr(self.model, "get_booster"):
            booster = self.model.get_booster()
            dmatrix = xgb.DMatrix(df_encoded, feature_names=self.model_columns)
            contribs = booster.predict(dmatrix, pred_contribs=True)[0]
            return np.asarray(contribs[:-1], dtype=float), float(contribs[-1])

        # Graceful fallback for unit tests / mock models without XGBoost or SHAP
        if hasattr(self.model, "feature_importances_"):
            imp = np.asarray(self.model.feature_importances_, dtype=float)
            centered = df_encoded.iloc[0].to_numpy(dtype=float)
            # Zero-centered heuristic sign when TreeSHAP isn't available
            contribs = imp * np.sign(centered) * 0.1
            return contribs, 0.0
        return np.zeros(len(self.model_columns), dtype=float), 0.0

    def explain_instance(
        self,
        df_encoded: pd.DataFrame,
        raw_data: Dict[str, Any],
        probability: float,
        threshold: float,
    ) -> Dict[str, Any]:
        """Generate aggregated SHAP contributions, plain-language summary, and HR actions."""
        raw_contribs, base_log_odds = self._compute_raw_shap(df_encoded)

        # Aggregate one-hot encoded contributions back to the base attribute
        grouped: Dict[str, float] = {}
        for col, val in zip(self.model_columns, raw_contribs):
            base = map_encoded_to_base_feature(col, self.nominal_cols)
            grouped[base] = grouped.get(base, 0.0) + float(val)

        # Build sorted factor list
        factors: List[Dict[str, Any]] = []
        for base, contrib in grouped.items():
            factors.append(
                {
                    "feature": base,
                    "label": FEATURE_LABELS.get(base, base),
                    "value": format_feature_value(base, raw_data),
                    "shap_value": round(contrib, 4),
                    "abs_impact": round(abs(contrib), 4),
                    "direction": "increases_risk" if contrib > 0 else "decreases_risk",
                }
            )

        factors.sort(key=lambda f: f["abs_impact"], reverse=True)
        risk_factors = [f for f in factors if f["shap_value"] > 0.01][:5]
        protective_factors = [f for f in factors if f["shap_value"] < -0.01][:5]

        # Ensure waterfall covers top 10 features + others
        top_contributors = factors[:10]
        base_probability = round(_sigmoid(base_log_odds), 4)
        risk_tier = classify_risk_tier(probability, threshold)

        summary = self._build_summary(
            risk_tier=risk_tier,
            probability=probability,
            threshold=threshold,
            risk_factors=risk_factors,
            protective_factors=protective_factors,
        )
        recommendations = self._build_recommendations(risk_factors, raw_data, risk_tier)

        return {
            "engine": self.engine,
            "base_log_odds": round(base_log_odds, 4),
            "base_probability": base_probability,
            "top_risk_factors": risk_factors,
            "protective_factors": protective_factors,
            "contributions": top_contributors,
            "summary": summary,
            "recommendations": recommendations,
        }

    def _build_summary(
        self,
        risk_tier: str,
        probability: float,
        threshold: float,
        risk_factors: List[Dict[str, Any]],
        protective_factors: List[Dict[str, Any]],
    ) -> str:
        pct = f"{probability * 100:.1f}%"
        thr = f"{threshold * 100:.1f}%"
        lead = {
            "High": f"This profile shows high attrition risk ({pct}, well above the {thr} decision threshold).",
            "Medium": f"This profile shows moderate attrition risk ({pct}, above the {thr} decision threshold).",
            "Low": f"This profile shows low attrition risk ({pct}, below the {thr} decision threshold).",
        }[risk_tier]

        parts = [lead]
        if risk_factors:
            top_up = ", ".join(f"{f['label']} ({f['value']})" for f in risk_factors[:3])
            parts.append(f"Primary factors pushing risk upward: {top_up}.")
        if protective_factors:
            top_down = ", ".join(f"{f['label']} ({f['value']})" for f in protective_factors[:2])
            parts.append(f"Key retention strengths offsetting risk: {top_down}.")
        return " ".join(parts)

    def _build_recommendations(
        self,
        risk_factors: List[Dict[str, Any]],
        raw_data: Dict[str, Any],
        risk_tier: str,
    ) -> List[Dict[str, Any]]:
        recs: List[Dict[str, Any]] = []
        seen = set()

        for factor in risk_factors:
            feat = factor["feature"]
            if feat in seen or feat not in RETENTION_PLAYBOOK:
                continue
            guide = RETENTION_PLAYBOOK[feat]
            recs.append(
                {
                    "feature": feat,
                    "feature_label": factor["label"],
                    "current_value": factor["value"],
                    "title": guide["title"],
                    "action": guide["action"],
                    "priority": "high" if risk_tier == "High" and guide["priority"] != "low" else guide["priority"],
                    "impact": factor["shap_value"],
                }
            )
            seen.add(feat)
            if len(recs) >= 4:
                break

        # Context-aware bonus tips when risk is elevated
        if risk_tier in ("High", "Medium") and not recs:
            recs.append(
                {
                    "feature": "OverTime",
                    "feature_label": "Engagement Check-In",
                    "current_value": f"Overtime: {raw_data.get('OverTime', 'No')}",
                    "title": "Schedule a proactive stay interview",
                    "action": "Hold a structured 1:1 to understand career goals, workload satisfaction, and near-term expectations.",
                    "priority": "medium",
                    "impact": 0.0,
                }
            )
        elif risk_tier == "Low" and len(recs) < 2:
            recs.append(
                {
                    "feature": "YearsInCurrentRole",
                    "feature_label": "Retention Momentum",
                    "current_value": format_feature_value("YearsInCurrentRole", raw_data),
                    "title": "Maintain engagement & recognition",
                    "action": "Continue regular feedback, recognize key contributions, and periodically revisit long-term growth opportunities.",
                    "priority": "low",
                    "impact": 0.0,
                }
            )
        return recs

    def get_global_importance(self, metric: str = "gain") -> Dict[str, Any]:
        """Return both grouped (base attribute) and encoded feature importance scores."""
        scores: Optional[Dict[str, float]] = None

        if HAS_XGB and hasattr(self.model, "get_booster") and metric in ("gain", "weight", "cover"):
            try:
                booster = self.model.get_booster()
                raw_scores = booster.get_score(importance_type=metric)
                if raw_scores:
                    scores = {col: float(raw_scores.get(col, 0.0)) for col in self.model_columns}
            except Exception:
                scores = None

        if scores is None:
            if hasattr(self.model, "feature_importances_"):
                importances = self.model.feature_importances_
                scores = {col: float(val) for col, val in zip(self.model_columns, importances)}
                metric = "importance"
            else:
                scores = {col: 0.0 for col in self.model_columns}
                metric = "importance"

        # Normalize to percentages
        total = sum(scores.values()) or 1.0
        encoded_list = [
            {
                "feature": col,
                "label": self._pretty_encoded_label(col),
                "base_feature": map_encoded_to_base_feature(col, self.nominal_cols),
                "score": round(val, 4),
                "pct": round((val / total) * 100, 2),
            }
            for col, val in scores.items()
            if val > 0
        ]
        encoded_list.sort(key=lambda item: item["score"], reverse=True)

        # Group one-hot columns back to base HR feature
        grouped_map: Dict[str, float] = {}
        for col, val in scores.items():
            base = map_encoded_to_base_feature(col, self.nominal_cols)
            grouped_map[base] = grouped_map.get(base, 0.0) + val

        grouped_total = sum(grouped_map.values()) or 1.0
        grouped_list = [
            {
                "feature": base,
                "label": FEATURE_LABELS.get(base, base),
                "score": round(val, 4),
                "pct": round((val / grouped_total) * 100, 2),
            }
            for base, val in grouped_map.items()
            if val > 0
        ]
        grouped_list.sort(key=lambda item: item["score"], reverse=True)

        return {
            "metric": metric,
            "engine": self.engine,
            "total_model_features": len(self.model_columns),
            "grouped": grouped_list[:15],
            "encoded": encoded_list[:20],
        }

    def _pretty_encoded_label(self, col_name: str) -> str:
        for nom in self.nominal_cols:
            prefix = f"{nom}_"
            if col_name.startswith(prefix):
                base_label = FEATURE_LABELS.get(nom, nom)
                category = col_name[len(prefix):]
                return f"{base_label}: {category}"
        return FEATURE_LABELS.get(col_name, col_name)
