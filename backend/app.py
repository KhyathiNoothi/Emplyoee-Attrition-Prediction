"""Flask application for Employee Attrition Prediction with RBAC, SHAP, Dashboard & Monitoring."""

import csv
import io
import json
import os
import time
from collections import defaultdict
from functools import wraps
from typing import Any, Dict, List, Optional, Tuple

import joblib
import pandas as pd
from flask import Flask, Response, jsonify, render_template, request, session

try:
    from .config import (
        BASELINE_STATS,
        DATABASE_PATH,
        DEFAULTS,
        DEPARTMENTS,
        EDUCATION_FIELDS,
        FRONTEND_DIR,
        GENDER_MAP,
        JOB_ROLES,
        MARITAL_STATUSES,
        METADATA_PATH,
        MODEL_COLUMNS_PATH,
        MODEL_PATH,
        NOMINAL_COLS_PATH,
        NUMERIC_RULES,
        OVERTIME_MAP,
        SAMPLE_EMPLOYEES,
        SECRET_KEY,
        THRESHOLD_PATH,
        TRAVEL_MAP,
        VALID_ROLES,
    )
    from .database import (
        authenticate_user,
        clear_sample_predictions,
        count_predictions,
        create_user,
        delete_prediction,
        get_prediction_by_id,
        get_user_by_id,
        init_db,
        list_audit_logs,
        list_predictions,
        list_users,
        log_audit,
        save_prediction,
        update_actual_outcome,
        update_user_role,
    )
    from .explainability import ModelExplainer, classify_risk_tier
    from .monitoring import compute_monitoring_report
except ImportError:
    from config import (
        BASELINE_STATS,
        DATABASE_PATH,
        DEFAULTS,
        DEPARTMENTS,
        EDUCATION_FIELDS,
        FRONTEND_DIR,
        GENDER_MAP,
        JOB_ROLES,
        MARITAL_STATUSES,
        METADATA_PATH,
        MODEL_COLUMNS_PATH,
        MODEL_PATH,
        NOMINAL_COLS_PATH,
        NUMERIC_RULES,
        OVERTIME_MAP,
        SAMPLE_EMPLOYEES,
        SECRET_KEY,
        THRESHOLD_PATH,
        TRAVEL_MAP,
        VALID_ROLES,
    )
    from database import (
        authenticate_user,
        clear_sample_predictions,
        count_predictions,
        create_user,
        delete_prediction,
        get_prediction_by_id,
        get_user_by_id,
        init_db,
        list_audit_logs,
        list_predictions,
        list_users,
        log_audit,
        save_prediction,
        update_actual_outcome,
        update_user_role,
    )
    from explainability import ModelExplainer, classify_risk_tier
    from monitoring import compute_monitoring_report


APP_VERSION = "2.0.0"


def _load_baseline_stats(metadata_path: str) -> Dict[str, Any]:
    if os.path.exists(metadata_path):
        try:
            with open(metadata_path, "r", encoding="utf-8") as fh:
                loaded = json.load(fh)
            if isinstance(loaded, dict) and "numeric_features" in loaded:
                return {**BASELINE_STATS, **loaded}
        except Exception:
            pass
    return BASELINE_STATS


def _normalize_binary(value: Any, true_label: str, false_label: str, default: str) -> str:
    if value is None or str(value).strip() == "":
        return default
    raw = str(value).strip().lower()
    if raw in (true_label.lower(), "1", "true", "y"):
        return true_label
    if raw in (false_label.lower(), "0", "false", "n"):
        return false_label
    raise ValueError(f"Expected '{true_label}' or '{false_label}', got '{value}'.")


def validate_and_merge_input(user_input: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[str], Optional[str]]:
    """Validate incoming employee attributes and merge with defaults."""
    if not isinstance(user_input, dict):
        raise ValueError("Request payload must be a JSON object.")

    employee_ref = user_input.get("employee_ref")
    employee_name = user_input.get("employee_name")

    merged = dict(DEFAULTS)
    for key, val in user_input.items():
        if key in ("employee_ref", "employee_name"):
            continue
        if val is not None and str(val).strip() != "":
            merged[key] = val

    # Binary & ordinal normalization
    merged["OverTime"] = _normalize_binary(merged.get("OverTime"), "Yes", "No", "No")
    merged["Gender"] = _normalize_binary(merged.get("Gender"), "Male", "Female", "Male")

    travel = str(merged.get("BusinessTravel", "Travel_Rarely")).strip()
    if travel not in TRAVEL_MAP:
        raise ValueError(f"Invalid BusinessTravel value '{travel}'.")
    merged["BusinessTravel"] = travel

    # Numeric field coercion & bounds checking
    for field, (low, high, is_int) in NUMERIC_RULES.items():
        if field not in merged:
            continue
        try:
            num = float(merged[field])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"'{field}' must be a valid number.") from exc
        if num < low or num > high:
            raise ValueError(f"'{field}' must be between {low} and {high}.")
        merged[field] = int(round(num)) if is_int else round(num, 2)

    # Ensure key categorical fields are strings
    for cat_field, allowed in (
        ("JobRole", JOB_ROLES),
        ("Department", DEPARTMENTS),
        ("EducationField", EDUCATION_FIELDS),
        ("MaritalStatus", MARITAL_STATUSES),
    ):
        val = str(merged.get(cat_field, "")).strip()
        if not val:
            raise ValueError(f"'{cat_field}' is required.")
        if allowed and val not in allowed:
            raise ValueError(f"Invalid {cat_field} value '{val}'.")
        merged[cat_field] = val

    return merged, employee_ref, employee_name


def preprocess_dataframe(
    data: Dict[str, Any],
    model_columns: List[str],
    nominal_cols: List[str],
) -> pd.DataFrame:
    """Convert validated employee dict into the exact encoded model feature matrix."""
    df = pd.DataFrame([data])
    df["Gender"] = df["Gender"].map(GENDER_MAP).fillna(1)
    df["OverTime"] = df["OverTime"].map(OVERTIME_MAP).fillna(0)
    df["BusinessTravel"] = df["BusinessTravel"].map(TRAVEL_MAP).fillna(1)

    present_nominal = [col for col in nominal_cols if col in df.columns]
    if present_nominal:
        df = pd.get_dummies(df, columns=present_nominal)

    df = df.reindex(columns=model_columns, fill_value=0)
    df = df.astype(float)
    return df


def create_app(
    test_config: Optional[Dict[str, Any]] = None,
    seed_demo: Optional[bool] = None,
) -> Flask:
    flask_app = Flask(
        __name__,
        template_folder=FRONTEND_DIR,
        static_folder=FRONTEND_DIR,
        static_url_path="",
    )

    flask_app.config.update(
        SECRET_KEY=SECRET_KEY,
        DATABASE_PATH=DATABASE_PATH,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.environ.get("COOKIE_SECURE", "false").lower() == "true",
        MAX_CONTENT_LENGTH=5 * 1024 * 1024,  # 5 MB CSV upload limit
    )
    if test_config:
        flask_app.config.update(test_config)

    db_path = flask_app.config["DATABASE_PATH"]
    init_db(db_path)

    # Load model artifacts (supports injecting mocks via test_config)
    if test_config and "MODEL" in test_config:
        model = test_config["MODEL"]
        model_columns = list(test_config["MODEL_COLUMNS"])
        threshold = float(test_config.get("THRESHOLD", 0.41))
        nominal_cols = list(test_config.get("NOMINAL_COLS", []))
    else:
        model = joblib.load(MODEL_PATH)
        model_columns = list(joblib.load(MODEL_COLUMNS_PATH))
        threshold = float(joblib.load(THRESHOLD_PATH))
        nominal_cols = list(joblib.load(NOMINAL_COLS_PATH))

    explainer = ModelExplainer(model, model_columns, nominal_cols)
    baseline_stats = _load_baseline_stats(METADATA_PATH)

    flask_app.extensions["model"] = model
    flask_app.extensions["model_columns"] = model_columns
    flask_app.extensions["threshold"] = threshold
    flask_app.extensions["nominal_cols"] = nominal_cols
    flask_app.extensions["explainer"] = explainer
    flask_app.extensions["baseline_stats"] = baseline_stats

    def run_single_prediction(raw_payload: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], Optional[str], Optional[str], float]:
        merged, emp_ref, emp_name = validate_and_merge_input(raw_payload)
        start = time.perf_counter()
        df_encoded = preprocess_dataframe(merged, model_columns, nominal_cols)
        proba = float(model.predict_proba(df_encoded)[0][1])
        pred = int(proba >= threshold)
        risk_tier = classify_risk_tier(proba, threshold)
        explanation = explainer.explain_instance(df_encoded, merged, proba, threshold)
        latency_ms = (time.perf_counter() - start) * 1000.0

        result = {
            "prediction": pred,
            "probability": round(proba, 4),
            "threshold": round(threshold, 4),
            "risk_tier": risk_tier,
            "label": "Likely to Leave" if pred == 1 else "Likely to Stay",
            "latency_ms": round(latency_ms, 2),
            "explanation": explanation,
        }
        return result, merged, emp_ref, emp_name, latency_ms

    def seed_sample_cohort() -> int:
        seeded = 0
        for emp in SAMPLE_EMPLOYEES:
            try:
                result, merged, emp_ref, emp_name, latency_ms = run_single_prediction(emp)
                save_prediction(
                    db_path=db_path,
                    employee_ref=emp_ref,
                    employee_name=emp_name,
                    input_data=merged,
                    result=result,
                    latency_ms=latency_ms,
                    predicted_by_user_id=None,
                    is_sample=True,
                )
                seeded += 1
            except Exception:
                continue
        return seeded

    should_seed = (
        seed_demo
        if seed_demo is not None
        else os.environ.get("SEED_DEMO_DATA", "true").lower() == "true"
    )
    if should_seed and count_predictions(db_path) == 0:
        seed_sample_cohort()

    # ---------- Auth Helpers ----------

    def get_current_user() -> Optional[Dict[str, Any]]:
        uid = session.get("user_id")
        if not uid:
            return None
        user = get_user_by_id(db_path, int(uid))
        if not user:
            session.clear()
        return user

    def require_auth(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            user = get_current_user()
            if not user:
                return jsonify({"error": "Authentication required. Please sign in."}), 401
            return fn(user, *args, **kwargs)

        return wrapper

    def require_roles(*allowed_roles: str):
        def decorator(fn):
            @wraps(fn)
            def wrapper(*args, **kwargs):
                user = get_current_user()
                if not user:
                    return jsonify({"error": "Authentication required. Please sign in."}), 401
                if user["role"] not in allowed_roles:
                    return (
                        jsonify(
                            {
                                "error": "Insufficient permissions for this resource.",
                                "required_roles": list(allowed_roles),
                                "your_role": user["role"],
                            }
                        ),
                        403,
                    )
                return fn(user, *args, **kwargs)

            return wrapper

        return decorator

    # ---------- Public & Frontend Routes ----------

    @flask_app.route("/")
    def home():
        return render_template("index.html")

    @flask_app.route("/health", methods=["GET"])
    def health():
        return jsonify(
            {
                "status": "ok",
                "version": APP_VERSION,
                "model_loaded": model is not None,
                "model_features": len(model_columns),
                "threshold": round(threshold, 4),
                "explainer_engine": explainer.engine,
            }
        )

    @flask_app.route("/api/meta", methods=["GET"])
    def meta():
        return jsonify(
            {
                "job_roles": JOB_ROLES,
                "departments": DEPARTMENTS,
                "education_fields": EDUCATION_FIELDS,
                "marital_statuses": MARITAL_STATUSES,
                "business_travel": list(TRAVEL_MAP.keys()),
                "defaults": DEFAULTS,
                "threshold": round(threshold, 4),
                "valid_roles": list(VALID_ROLES),
                "explainer_engine": explainer.engine,
                "baseline_metrics": baseline_stats["model_metrics"],
                "dataset_name": baseline_stats["dataset_name"],
            }
        )

    # ---------- Authentication Routes ----------

    @flask_app.route("/api/auth/me", methods=["GET"])
    def auth_me():
        user = get_current_user()
        if not user:
            return jsonify({"authenticated": False, "user": None})
        return jsonify({"authenticated": True, "user": user})

    @flask_app.route("/api/auth/register", methods=["POST"])
    def auth_register():
        payload = request.get_json(silent=True) or {}
        try:
            user = create_user(
                db_path=db_path,
                email=str(payload.get("email", "")),
                full_name=str(payload.get("full_name", "")),
                password=str(payload.get("password", "")),
                department=str(payload.get("department", "Research & Development")),
                role="employee",  # Self-signup always receives least-privilege role
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        session["user_id"] = user["id"]
        log_audit(db_path, "USER_REGISTERED", f"New employee account created: {user['email']}", user["id"], user["email"])
        return jsonify({"user": user}), 201

    @flask_app.route("/api/auth/login", methods=["POST"])
    def auth_login():
        payload = request.get_json(silent=True) or {}
        email = str(payload.get("email", "")).strip()
        password = str(payload.get("password", ""))
        if not email or not password:
            return jsonify({"error": "Email and password are required."}), 400

        user = authenticate_user(db_path, email, password)
        if not user:
            log_audit(db_path, "LOGIN_FAILED", f"Failed login attempt for {email}", None, email)
            return jsonify({"error": "Invalid email or password."}), 401

        session["user_id"] = user["id"]
        log_audit(db_path, "USER_LOGIN", f"Signed in as {user['role']}", user["id"], user["email"])
        return jsonify({"user": user})

    @flask_app.route("/api/auth/logout", methods=["POST"])
    def auth_logout():
        user = get_current_user()
        if user:
            log_audit(db_path, "USER_LOGOUT", "Signed out", user["id"], user["email"])
        session.clear()
        return jsonify({"ok": True})

    # ---------- Prediction & Explainability Routes ----------

    @flask_app.route("/predict", methods=["POST"])
    @require_auth
    def predict(user: Dict[str, Any]):
        payload = request.get_json(silent=True)
        if not payload:
            return jsonify({"error": "Invalid or empty JSON payload."}), 400

        try:
            result, merged, emp_ref, emp_name, latency_ms = run_single_prediction(payload)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        pred_id = save_prediction(
            db_path=db_path,
            employee_ref=emp_ref,
            employee_name=emp_name or (user["full_name"] if user["role"] == "employee" else None),
            input_data=merged,
            result=result,
            latency_ms=latency_ms,
            predicted_by_user_id=user["id"],
            is_sample=False,
        )
        result["prediction_id"] = pred_id
        result["employee_ref"] = emp_ref or f"PRED-{pred_id:04d}"
        result["employee_name"] = emp_name or (user["full_name"] if user["role"] == "employee" else "Unnamed Employee")

        log_audit(
            db_path,
            "PREDICTION_CREATED",
            f"Scored {result['employee_ref']} ({result['risk_tier']} risk, {result['probability'] * 100:.1f}%)",
            user["id"],
            user["email"],
        )
        return jsonify(result)

    @flask_app.route("/api/my-predictions", methods=["GET"])
    @require_auth
    def my_predictions(user: Dict[str, Any]):
        items = list_predictions(
            db_path=db_path,
            user_id=user["id"],
            include_samples=False,
            limit=50,
            include_details=True,
        )
        return jsonify({"predictions": items})

    @flask_app.route("/api/explain/global", methods=["GET"])
    @require_auth
    def explain_global(_user: Dict[str, Any]):
        metric = request.args.get("metric", "gain").lower()
        if metric not in ("gain", "weight", "cover", "importance"):
            metric = "gain"
        return jsonify(explainer.get_global_importance(metric=metric))

    # ---------- HR Manager & Admin Routes ----------

    @flask_app.route("/api/dashboard/summary", methods=["GET"])
    @require_roles("hr_manager", "admin")
    def dashboard_summary(_user: Dict[str, Any]):
        include_samples = request.args.get("include_samples", "true").lower() != "false"
        records = list_predictions(db_path=db_path, include_samples=include_samples, limit=1000)

        total = len(records)
        if total == 0:
            return jsonify(
                {
                    "total_assessed": 0,
                    "high_risk_count": 0,
                    "medium_risk_count": 0,
                    "low_risk_count": 0,
                    "avg_risk": 0.0,
                    "overtime_high_risk_rate": 0.0,
                    "likely_to_leave_count": 0,
                    "sample_count": 0,
                    "live_count": 0,
                    "risk_distribution": {"High": 0, "Medium": 0, "Low": 0},
                    "by_department": [],
                    "by_role": [],
                    "top_drivers": [],
                }
            )

        tier_counts = {"High": 0, "Medium": 0, "Low": 0}
        dept_map: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"count": 0, "high": 0, "sum_prob": 0.0})
        role_map: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"count": 0, "sum_prob": 0.0})
        driver_counts: Dict[str, int] = defaultdict(int)

        overtime_total = 0
        overtime_elevated = 0
        sample_count = 0

        for rec in records:
            tier = rec["risk_tier"]
            tier_counts[tier] = tier_counts.get(tier, 0) + 1
            prob = float(rec["probability"])
            dept = rec["department"]
            dept_map[dept]["count"] += 1
            dept_map[dept]["sum_prob"] += prob
            if tier == "High":
                dept_map[dept]["high"] += 1

            role = rec["job_role"]
            role_map[role]["count"] += 1
            role_map[role]["sum_prob"] += prob

            if rec.get("top_driver"):
                driver_counts[rec["top_driver"]] += 1

            if rec["overtime"] == "Yes":
                overtime_total += 1
                if rec["prediction"] == 1:
                    overtime_elevated += 1

            if rec["is_sample"]:
                sample_count += 1

        by_department = [
            {
                "department": dept,
                "count": info["count"],
                "high_risk": info["high"],
                "avg_risk": round(info["sum_prob"] / info["count"], 4),
            }
            for dept, info in sorted(dept_map.items())
        ]

        by_role = [
            {
                "job_role": role,
                "count": info["count"],
                "avg_risk": round(info["sum_prob"] / info["count"], 4),
            }
            for role, info in sorted(role_map.items(), key=lambda x: x[1]["sum_prob"] / x[1]["count"], reverse=True)
        ]

        top_drivers = [
            {"driver": k, "count": v}
            for k, v in sorted(driver_counts.items(), key=lambda x: x[1], reverse=True)[:6]
        ]

        return jsonify(
            {
                "total_assessed": total,
                "high_risk_count": tier_counts["High"],
                "medium_risk_count": tier_counts["Medium"],
                "low_risk_count": tier_counts["Low"],
                "likely_to_leave_count": sum(1 for r in records if r["prediction"] == 1),
                "avg_risk": round(sum(float(r["probability"]) for r in records) / total, 4),
                "overtime_high_risk_rate": round(overtime_elevated / overtime_total, 4) if overtime_total else 0.0,
                "sample_count": sample_count,
                "live_count": total - sample_count,
                "risk_distribution": tier_counts,
                "by_department": by_department,
                "by_role": by_role,
                "top_drivers": top_drivers,
            }
        )

    @flask_app.route("/api/predictions", methods=["GET"])
    @require_roles("hr_manager", "admin")
    def get_predictions(_user: Dict[str, Any]):
        department = request.args.get("department") or None
        risk_tier = request.args.get("risk_tier") or None
        search = request.args.get("search") or None
        include_samples = request.args.get("include_samples", "true").lower() != "false"
        try:
            limit = min(max(int(request.args.get("limit", 200)), 1), 500)
        except ValueError:
            limit = 200

        items = list_predictions(
            db_path=db_path,
            department=department,
            risk_tier=risk_tier,
            search=search,
            include_samples=include_samples,
            limit=limit,
            include_details=False,
        )
        return jsonify({"predictions": items, "count": len(items)})

    @flask_app.route("/api/predictions/<int:pred_id>", methods=["GET"])
    @require_auth
    def get_prediction_detail(user: Dict[str, Any], pred_id: int):
        item = get_prediction_by_id(db_path, pred_id)
        if not item:
            return jsonify({"error": "Prediction record not found."}), 404
        # Employees can only inspect their own records
        if user["role"] == "employee" and item["predicted_by_user_id"] != user["id"]:
            return jsonify({"error": "Insufficient permissions to view this record."}), 403
        return jsonify(item)

    @flask_app.route("/api/predictions/<int:pred_id>/outcome", methods=["POST"])
    @require_roles("hr_manager", "admin")
    def record_outcome(user: Dict[str, Any], pred_id: int):
        payload = request.get_json(silent=True) or {}
        outcome = str(payload.get("outcome", "")).strip()
        try:
            updated = update_actual_outcome(db_path, pred_id, outcome)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        if not updated:
            return jsonify({"error": "Prediction record not found."}), 404
        log_audit(db_path, "OUTCOME_RECORDED", f"Marked #{pred_id} actual outcome as {outcome}", user["id"], user["email"])
        return jsonify(updated)

    @flask_app.route("/api/predictions/<int:pred_id>", methods=["DELETE"])
    @require_roles("hr_manager", "admin")
    def remove_prediction(user: Dict[str, Any], pred_id: int):
        deleted = delete_prediction(db_path, pred_id)
        if not deleted:
            return jsonify({"error": "Prediction record not found."}), 404
        log_audit(db_path, "PREDICTION_DELETED", f"Deleted prediction #{pred_id}", user["id"], user["email"])
        return jsonify({"ok": True})

    @flask_app.route("/api/predict-batch", methods=["POST"])
    @require_roles("hr_manager", "admin")
    def predict_batch(user: Dict[str, Any]):
        if "file" not in request.files:
            return jsonify({"error": "Please upload a CSV file under the 'file' field."}), 400
        file = request.files["file"]
        if not file.filename or not file.filename.lower().endswith(".csv"):
            return jsonify({"error": "Only .csv files are supported."}), 400

        try:
            content = file.read().decode("utf-8-sig")
            reader = csv.DictReader(io.StringIO(content))
            rows = list(reader)
        except Exception as exc:
            return jsonify({"error": f"Could not parse CSV file: {exc}"}), 400

        if not rows:
            return jsonify({"error": "The uploaded CSV file has no rows."}), 400
        if len(rows) > 250:
            return jsonify({"error": "Maximum 250 employees per batch upload."}), 400

        scored = []
        errors = []
        for idx, row in enumerate(rows, start=1):
            cleaned = {k.strip(): v for k, v in row.items() if k is not None}
            try:
                result, merged, emp_ref, emp_name, latency_ms = run_single_prediction(cleaned)
                pred_id = save_prediction(
                    db_path=db_path,
                    employee_ref=emp_ref or f"CSV-{idx:03d}",
                    employee_name=emp_name or f"Employee #{idx}",
                    input_data=merged,
                    result=result,
                    latency_ms=latency_ms,
                    predicted_by_user_id=user["id"],
                    is_sample=False,
                )
                scored.append(
                    {
                        "id": pred_id,
                        "employee_ref": emp_ref or f"CSV-{idx:03d}",
                        "employee_name": emp_name or f"Employee #{idx}",
                        "department": merged["Department"],
                        "job_role": merged["JobRole"],
                        "probability": result["probability"],
                        "risk_tier": result["risk_tier"],
                        "label": result["label"],
                    }
                )
            except ValueError as exc:
                errors.append({"row": idx, "error": str(exc)})

        log_audit(
            db_path,
            "BATCH_PREDICTION",
            f"Scored {len(scored)} rows ({len(errors)} errors) from {file.filename}",
            user["id"],
            user["email"],
        )
        return jsonify({"scored_count": len(scored), "error_count": len(errors), "results": scored, "errors": errors})

    @flask_app.route("/api/predictions/export", methods=["GET"])
    @require_roles("hr_manager", "admin")
    def export_predictions(user: Dict[str, Any]):
        include_samples = request.args.get("include_samples", "true").lower() != "false"
        records = list_predictions(db_path=db_path, include_samples=include_samples, limit=1000)
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(
            [
                "ID",
                "Employee Ref",
                "Employee Name",
                "Department",
                "Job Role",
                "OverTime",
                "Monthly Income",
                "Probability",
                "Risk Tier",
                "Prediction",
                "Top Risk Driver",
                "Actual Outcome",
                "Demo Data",
                "Created At",
            ]
        )
        for rec in records:
            writer.writerow(
                [
                    rec["id"],
                    rec["employee_ref"],
                    rec["employee_name"],
                    rec["department"],
                    rec["job_role"],
                    rec["overtime"],
                    rec["monthly_income"],
                    rec["probability"],
                    rec["risk_tier"],
                    rec["label"],
                    rec["top_driver"] or "",
                    rec["actual_outcome"] or "",
                    "Yes" if rec["is_sample"] else "No",
                    rec["created_at"],
                ]
            )
        log_audit(db_path, "REPORT_EXPORTED", f"Exported {len(records)} records to CSV", user["id"], user["email"])
        return Response(
            output.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=attrition_risk_report.csv"},
        )

    @flask_app.route("/api/monitoring", methods=["GET"])
    @require_roles("hr_manager", "admin")
    def monitoring(_user: Dict[str, Any]):
        include_samples = request.args.get("include_samples", "true").lower() != "false"
        report = compute_monitoring_report(
            db_path=db_path,
            threshold=threshold,
            baseline_stats=baseline_stats,
            include_samples=include_samples,
        )
        return jsonify(report)

    # ---------- Admin Routes ----------

    @flask_app.route("/api/admin/users", methods=["GET"])
    @require_roles("admin")
    def admin_users(_user: Dict[str, Any]):
        return jsonify({"users": list_users(db_path)})

    @flask_app.route("/api/admin/users/<int:target_user_id>/role", methods=["PATCH"])
    @require_roles("admin")
    def admin_update_role(user: Dict[str, Any], target_user_id: int):
        payload = request.get_json(silent=True) or {}
        new_role = str(payload.get("role", "")).strip()
        if target_user_id == user["id"] and new_role != "admin":
            return jsonify({"error": "You cannot remove your own admin role."}), 400
        try:
            updated = update_user_role(db_path, target_user_id, new_role)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        if not updated:
            return jsonify({"error": "User not found."}), 404
        log_audit(db_path, "ROLE_UPDATED", f"Updated {updated['email']} to {new_role}", user["id"], user["email"])
        return jsonify({"user": updated})

    @flask_app.route("/api/admin/audit-logs", methods=["GET"])
    @require_roles("admin")
    def admin_audit_logs(_user: Dict[str, Any]):
        return jsonify({"logs": list_audit_logs(db_path, limit=40)})

    @flask_app.route("/api/admin/demo-data", methods=["DELETE"])
    @require_roles("admin")
    def admin_clear_demo(user: Dict[str, Any]):
        deleted = clear_sample_predictions(db_path)
        log_audit(db_path, "DEMO_DATA_CLEARED", f"Removed {deleted} demo cohort records", user["id"], user["email"])
        return jsonify({"deleted": deleted})

    @flask_app.route("/api/admin/demo-data/seed", methods=["POST"])
    @require_roles("admin")
    def admin_seed_demo(user: Dict[str, Any]):
        seeded = seed_sample_cohort()
        log_audit(db_path, "DEMO_DATA_SEEDED", f"Added {seeded} demo cohort records", user["id"], user["email"])
        return jsonify({"seeded": seeded})

    return flask_app


# Default WSGI entrypoint (works for `gunicorn backend.app:app` and `python app.py`)
# Set SKIP_DEFAULT_APP_INIT=true in isolated unit tests that inject mock models.
app = None if os.environ.get("SKIP_DEFAULT_APP_INIT", "false").lower() == "true" else create_app()


if __name__ == "__main__":
    if app is None:
        app = create_app()
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "true").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)
