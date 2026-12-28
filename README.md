# AttritionSense — Employee Attrition Prediction & Risk Analytics

An end-to-end **explainable machine learning web application** that predicts employee attrition risk using a tuned **XGBoost classifier**, **TreeSHAP explainability**, **role-based access control**, **interactive risk dashboards**, and **automated model monitoring**.

---

## ✨ What's Included

### 🎨 Light, Responsive Web Interface
- Clean light-mode design system with accessible contrast, subtle elevation, and mobile/tablet-responsive sidebar layout
- Multi-view single-page workspace served directly by Flask (no frontend build step required)
- Quick sample presets (**High Risk**, **Mid-Career**, **Low Risk**) and collapsible optional advanced attributes

### 🔐 Authentication & Role-Based Access Control (RBAC)
- Flask session-based auth with salted password hashing (`Werkzeug`), `HttpOnly`/`SameSite=Lax` cookies, and SQLite persistence (`backend/database.py`)
- Three enforced roles:
  - **Employee**: Run self-check attrition predictions, view personalized explanations, inspect own assessment history, explore global feature importance
  - **HR Manager**: All employee features + **Employee Risk Dashboard**, **Batch CSV Scoring**, **CSV Report Export**, **Outcome Feedback**, and **Model Monitoring**
  - **Admin**: Full access + **User Role Management**, **Demo Cohort Controls**, and **Security/Audit Logs**
- Self-registration always creates least-privilege `employee` accounts

> **Demo Accounts (for local evaluation only — change via `.env` in production):**
> - Admin: `admin@attritionsense.local` / `Admin@123`
> - HR Manager: `hr@attritionsense.local` / `HrManager@123`
> - Employee: `employee@attritionsense.local` / `Employee@123`

### 🧠 Explainable AI (TreeSHAP) & Personalized Guidance
- `backend/explainability.py` uses **`shap.TreeExplainer`** when available and automatically falls back to **XGBoost's native `pred_contribs=True` (exact TreeSHAP)** for lightweight deployments
- Collapses one-hot encoded columns back to readable HR attributes (`JobRole`, `Department`, `EducationField`, `OverTime`, etc.)
- Generates for every prediction:
  - Risk tier (`Low` / `Medium` / `High`) relative to the optimized decision threshold
  - Divergent SHAP contribution bar chart (Chart.js)
  - Plain-language personalized narrative summary
  - Top risk-increasing vs. protective factors
  - Tailored, actionable HR retention recommendations
- Interactive **Global Feature Importance** explorer (toggle between *By HR Attribute* vs. *Encoded Features*, and *Gain* / *Weight* / *Cover*)

### 📊 Employee Risk Dashboard & Batch Scoring
- Real-time KPIs: total assessed, high-risk profiles, average attrition risk, overtime high-risk rate
- Interactive Chart.js visualizations: risk tier doughnut, department risk bar chart, top attrition drivers
- Searchable/filterable employee risk register with click-to-inspect SHAP modal and actual-outcome tracking
- **Batch CSV Upload** (`POST /api/predict-batch`, up to 250 rows) with downloadable template CSV
- **CSV Export** (`GET /api/predictions/export`)
- First launch seeds 10 clearly badged **`DEMO`** cohort records so the dashboard is immediately explorable (toggleable or clearable by Admins)

### 📈 Automated Model Monitoring & Feedback Loop
- `backend/monitoring.py` tracks prediction volume, predicted leave rate vs. baseline, inference latency (avg & P95), overtime rate shifts, and probability distribution
- **Feature Input Drift Detection** via standardized mean shift (z-score) against IBM HR baseline statistics (auto-updated when retraining via `training/train_pipeline.py`)
- **Human-in-the-loop Feedback**: HR managers can record actual outcomes (`Left` / `Stayed`) to compute live **Accuracy, Precision, Recall, F1 Score, and Confusion Matrix**

### 🐳 Docker, CI & Automated Testing
- Production `Dockerfile` (Python 3.11 slim, non-root user, Gunicorn, `/health` healthcheck) & `docker-compose.yml` with persistent SQLite volume
- GitHub Actions CI (`.github/workflows/ci.yml`): lint, compile check, `pytest`, and Docker build validation
- Automated `pytest` suite (`tests/test_api.py`, `tests/test_monitoring_explainability.py`) covering auth, RBAC, validation, SHAP explanations, batch CSV scoring, drift alerts, and feedback metrics

### 🔁 Multi-Dataset Retraining Pipeline (Ready for Additional Data)
- `training/train_pipeline.py` lets you combine the IBM HR Analytics dataset with additional compatible HR CSV datasets, run stratified 5-fold `RandomizedSearchCV`, optimize the precision-recall decision threshold, and write updated model artifacts + `backend/model_metadata.json` for drift monitoring.
- *Note: External HR datasets were not fetched in this update, so the existing tuned `backend/xgb_attrition_model.pkl` is preserved until you supply additional CSV files.*

---

## 🗂️ Project Structure

```text
Emplyoee-Attrition-Prediction/
├── backend/
│   ├── app.py                   # Flask API factory, auth/RBAC, routes, batch CSV
│   ├── config.py                # Feature metadata, defaults, playbook, baseline stats
│   ├── database.py              # SQLite persistence (users, predictions, audit logs)
│   ├── explainability.py        # TreeSHAP + global importance + narratives
│   ├── monitoring.py            # Drift detection, latency & feedback metrics
│   ├── requirements.txt         # Runtime dependencies
│   ├── xgb_attrition_model.pkl  # Saved tuned XGBoost model
│   ├── model_columns.pkl        # Saved feature alignment columns
│   ├── decision_threshold.pkl   # Optimized threshold (~0.41)
│   └── nominal_cols.pkl         # One-hot encoded nominal column names
├── frontend/
│   ├── index.html               # Responsive SPA markup (Auth + 5 views + modals)
│   ├── style.css                # Airy light-mode design system & responsive grid
│   └── script.js                # State, API client, Chart.js visualizations
├── training/
│   └── train_pipeline.py        # Multi-dataset training & metadata export script
├── tests/
│   ├── test_api.py              # Auth, RBAC, prediction, batch CSV, export tests
│   └── test_monitoring_explainability.py
├── .github/workflows/ci.yml     # GitHub Actions CI pipeline
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── pytest.ini
└── requirements.txt
```

---

## ⚙️ Quick Start

### Option 1: Local Python
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt
python backend/app.py
```
Open `http://127.0.0.1:5000` in your browser.

### Option 2: Docker Compose
```bash
cp .env.example .env   # Windows: copy .env.example .env
docker compose up --build
```
Open `http://localhost:5000`. SQLite data persists in the `app_data` volume.

### Running Tests
```bash
SKIP_DEFAULT_APP_INIT=true pytest -v
```
*(PowerShell: `$env:SKIP_DEFAULT_APP_INIT="true"; pytest -v`)*

### Retraining With Additional HR Datasets
```bash
python training/train_pipeline.py \
  --datasets path/to/ibm_hr.csv path/to/additional_hr.csv \
  --output-dir backend \
  --n-iter 50
```

---

## 📊 Baseline Model Performance (IBM HR Dataset)

| Metric | Baseline | Tuned |
|--------|----------|-------|
| ROC-AUC | 0.758 | **0.763** |
| Precision (Attrition = Yes) | 0.46 | **0.61** |
| Recall (Attrition = Yes) | 0.45 | 0.43 |
| F1-Score (Attrition = Yes) | 0.45 | **0.50** |

> **Responsible AI Note:** Feature importance and SHAP values indicate predictive associations relied on by the model — not proof of individual causation. Use predictions to guide supportive retention conversations, not automated employment decisions.
