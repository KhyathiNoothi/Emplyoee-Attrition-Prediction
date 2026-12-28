"""Automated API, authentication, RBAC, and batch scoring tests."""

import io
import numpy as np
import pytest

from backend.app import create_app


class MockModel:
    """Lightweight deterministic classifier for isolated unit/API tests."""

    def __init__(self, columns):
        self.columns = list(columns)
        self.feature_importances_ = np.linspace(0.01, 0.2, len(self.columns))

    def predict_proba(self, df):
        probs = []
        for _, row in df.iterrows():
            score = 0.20
            if float(row.get("OverTime", 0)) == 1.0:
                score += 0.35
            if float(row.get("MonthlyIncome", 5000)) < 3500:
                score += 0.20
            if float(row.get("WorkLifeBalance", 3)) <= 2:
                score += 0.12
            score = min(max(score, 0.05), 0.95)
            probs.append([1.0 - score, score])
        return np.asarray(probs, dtype=float)


MOCK_COLUMNS = [
    "Age",
    "BusinessTravel",
    "DailyRate",
    "DistanceFromHome",
    "Education",
    "EnvironmentSatisfaction",
    "Gender",
    "HourlyRate",
    "JobInvolvement",
    "JobLevel",
    "JobSatisfaction",
    "MonthlyIncome",
    "MonthlyRate",
    "NumCompaniesWorked",
    "OverTime",
    "PercentSalaryHike",
    "PerformanceRating",
    "RelationshipSatisfaction",
    "StockOptionLevel",
    "TotalWorkingYears",
    "TrainingTimesLastYear",
    "WorkLifeBalance",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
    "Department_Human Resources",
    "Department_Research & Development",
    "Department_Sales",
    "EducationField_Human Resources",
    "EducationField_Life Sciences",
    "EducationField_Marketing",
    "EducationField_Medical",
    "EducationField_Other",
    "EducationField_Technical Degree",
    "JobRole_Healthcare Representative",
    "JobRole_Human Resources",
    "JobRole_Laboratory Technician",
    "JobRole_Manager",
    "JobRole_Manufacturing Director",
    "JobRole_Research Director",
    "JobRole_Research Scientist",
    "JobRole_Sales Executive",
    "JobRole_Sales Representative",
    "MaritalStatus_Divorced",
    "MaritalStatus_Married",
    "MaritalStatus_Single",
]


VALID_PAYLOAD = {
    "employee_ref": "EMP-TEST-1",
    "employee_name": "Taylor Morgan",
    "OverTime": "Yes",
    "JobLevel": 1,
    "JobRole": "Sales Representative",
    "StockOptionLevel": 0,
    "Department": "Sales",
    "TotalWorkingYears": 2,
    "YearsWithCurrManager": 0,
    "MonthlyIncome": 2800,
    "YearsInCurrentRole": 1,
    "WorkLifeBalance": 2,
    "NumCompaniesWorked": 4,
    "EducationField": "Marketing",
}


@pytest.fixture()
def app(tmp_path):
    db_file = tmp_path / "test_attrition.db"
    application = create_app(
        test_config={
            "TESTING": True,
            "DATABASE_PATH": str(db_file),
            "SECRET_KEY": "test-secret",
            "MODEL": MockModel(MOCK_COLUMNS),
            "MODEL_COLUMNS": MOCK_COLUMNS,
            "THRESHOLD": 0.41,
            "NOMINAL_COLS": ["Department", "EducationField", "JobRole", "MaritalStatus"],
        },
        seed_demo=False,
    )
    return application


@pytest.fixture()
def client(app):
    return app.test_client()


def login(client, email, password):
    return client.post("/api/auth/login", json={"email": email, "password": password})


def test_health_endpoint_is_public(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["threshold"] == 0.41


def test_unauthenticated_predict_blocked(client):
    resp = client.post("/predict", json=VALID_PAYLOAD)
    assert resp.status_code == 401


def test_register_login_logout_flow(client):
    reg = client.post(
        "/api/auth/register",
        json={
            "full_name": "Sam Patel",
            "email": "sam@company.test",
            "department": "Sales",
            "password": "StrongPassword1",
        },
    )
    assert reg.status_code == 201
    user = reg.get_json()["user"]
    assert user["role"] == "employee"

    # Duplicate email fails cleanly
    dup = client.post(
        "/api/auth/register",
        json={
            "full_name": "Sam Two",
            "email": "sam@company.test",
            "department": "Sales",
            "password": "StrongPassword1",
        },
    )
    assert dup.status_code == 400

    assert client.post("/api/auth/logout").status_code == 200
    assert client.get("/api/auth/me").get_json()["authenticated"] is False

    bad = login(client, "sam@company.test", "wrong-pass")
    assert bad.status_code == 401

    good = login(client, "sam@company.test", "StrongPassword1")
    assert good.status_code == 200


def test_rbac_enforcement(client):
    # Employee cannot access HR dashboard, monitoring, or admin users
    assert login(client, "employee@attritionsense.local", "Employee@123").status_code == 200
    assert client.get("/api/dashboard/summary").status_code == 403
    assert client.get("/api/monitoring").status_code == 403
    assert client.get("/api/admin/users").status_code == 403
    assert client.get("/api/explain/global").status_code == 200

    # HR Manager can access dashboard & monitoring, but NOT admin users
    client.post("/api/auth/logout")
    assert login(client, "hr@attritionsense.local", "HrManager@123").status_code == 200
    assert client.get("/api/dashboard/summary").status_code == 200
    assert client.get("/api/monitoring").status_code == 200
    assert client.get("/api/admin/users").status_code == 403

    # Admin accesses everything
    client.post("/api/auth/logout")
    assert login(client, "admin@attritionsense.local", "Admin@123").status_code == 200
    assert client.get("/api/admin/users").status_code == 200
    assert client.get("/api/admin/audit-logs").status_code == 200


def test_predict_returns_shap_explanation_and_recommendations(client):
    login(client, "employee@attritionsense.local", "Employee@123")
    resp = client.post("/predict", json=VALID_PAYLOAD)
    assert resp.status_code == 200
    data = resp.get_json()

    assert data["prediction"] == 1
    assert data["label"] == "Likely to Leave"
    assert data["risk_tier"] == "High"
    assert data["probability"] > 0.7
    assert "explanation" in data
    assert "summary" in data["explanation"]
    assert len(data["explanation"]["contributions"]) > 0
    assert len(data["explanation"]["recommendations"]) > 0

    # Appears in employee's own history
    hist = client.get("/api/my-predictions").get_json()["predictions"]
    assert len(hist) == 1
    assert hist[0]["employee_ref"] == "EMP-TEST-1"


def test_predict_validation_errors(client):
    login(client, "employee@attritionsense.local", "Employee@123")
    bad_payload = {**VALID_PAYLOAD, "WorkLifeBalance": 9}
    resp = client.post("/predict", json=bad_payload)
    assert resp.status_code == 400
    assert "WorkLifeBalance" in resp.get_json()["error"]


def test_batch_csv_outcome_feedback_and_export(client):
    login(client, "hr@attritionsense.local", "HrManager@123")
    csv_content = (
        "employee_ref,employee_name,OverTime,JobLevel,JobRole,StockOptionLevel,Department,"
        "TotalWorkingYears,YearsWithCurrManager,MonthlyIncome,YearsInCurrentRole,WorkLifeBalance,"
        "NumCompaniesWorked,EducationField\n"
        "CSV-1,Alice One,Yes,1,Sales Representative,0,Sales,2,0,2600,1,1,4,Marketing\n"
        "CSV-2,Bob Two,No,4,Research Director,2,Research & Development,18,6,14000,5,4,1,Life Sciences\n"
    )
    resp = client.post(
        "/api/predict-batch",
        data={"file": (io.BytesIO(csv_content.encode("utf-8")), "employees.csv")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    batch = resp.get_json()
    assert batch["scored_count"] == 2
    assert batch["error_count"] == 0

    # Record actual outcomes for both rows
    first_id = batch["results"][0]["id"]
    second_id = batch["results"][1]["id"]
    assert client.post(f"/api/predictions/{first_id}/outcome", json={"outcome": "Left"}).status_code == 200
    assert client.post(f"/api/predictions/{second_id}/outcome", json={"outcome": "Stayed"}).status_code == 200

    # Monitoring picks up feedback metrics
    mon = client.get("/api/monitoring").get_json()
    assert mon["total_predictions"] == 2
    assert mon["feedback_metrics"]["labeled_count"] == 2
    assert mon["feedback_metrics"]["accuracy"] == 1.0

    # CSV Export works
    export = client.get("/api/predictions/export")
    assert export.status_code == 200
    assert "text/csv" in export.content_type
    assert b"Alice One" in export.data
