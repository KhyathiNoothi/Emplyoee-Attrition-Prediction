# 👩‍💼 Employee Attrition Prediction

An end-to-end **machine learning application** that predicts whether an employee is likely to leave an organization using the **IBM HR Analytics Employee Attrition & Performance dataset**.

The project combines data preprocessing, exploratory analysis, feature engineering, **XGBoost classification**, hyperparameter tuning, threshold optimization, and a Flask-based web application.

---

## ✨ Features

### 📊 Data Analysis & Preprocessing

- Data cleaning and preprocessing
- Exploratory data analysis
- Handling categorical features
- Binary, ordinal, and one-hot encoding
- Stratified train-test splitting
- Handling class imbalance

### 🤖 XGBoost Classification

- XGBoost-based employee attrition prediction
- Class imbalance handling using `scale_pos_weight`
- Hyperparameter tuning using `RandomizedSearchCV`
- 5-fold cross-validation
- ROC-AUC based model optimization

### 🎯 Decision Threshold Optimization

Instead of relying only on the default classification threshold, the project uses the **precision-recall curve** to select a custom decision threshold.

This helps improve the model's ability to identify employees belonging to the minority attrition class.

### 🔍 Feature Importance

The model is used to identify important factors associated with employee attrition, including:

- Overtime
- Job Level
- Job Role
- Stock Option Level
- Department
- Total Working Years
- Years With Current Manager
- Monthly Income
- Years In Current Role

### 🌐 Web Application

- Simple employee information form
- Flask backend for prediction
- Real-time prediction through an API
- Probability score for the prediction
- Easy-to-understand output:
  - **Likely to Leave**
  - **Likely to Stay**

---

# 🏗️ Architecture

```text
                    ┌─────────────────┐
                    │      User       │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │    Frontend     │
                    │  HTML/CSS/JS    │
                    └────────┬────────┘
                             │
                       Employee Data
                             │
                             ▼
                    ┌─────────────────┐
                    │ Flask Backend   │
                    │     /predict    │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │  Preprocessing  │
                    │   & Encoding    │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │ XGBoost Model   │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │   Prediction    │
                    │ + Probability   │
                    └─────────────────┘
```

---

# 🔄 Machine Learning Workflow

```text
Raw Employee Data
        ↓
Data Cleaning
        ↓
Exploratory Data Analysis
        ↓
Feature Encoding
        ↓
Train-Test Split
        ↓
Class Imbalance Handling
        ↓
XGBoost Training
        ↓
Hyperparameter Tuning
        ↓
Decision Threshold Tuning
        ↓
Feature Importance Analysis
        ↓
Model Evaluation
        ↓
Flask Deployment
        ↓
Employee Attrition Prediction
```

---

# 📚 Dataset

The project uses the **IBM HR Analytics Employee Attrition & Performance dataset**.

The dataset contains:

- **1,470 employee records**
- **35 attributes**
- Employee demographics
- Job information
- Compensation details
- Satisfaction measures
- Work experience
- Tenure-related information

### 🎯 Target Variable

The target variable is:

```text
Attrition
```

with two possible values:

```text
Yes → Employee is likely to leave
No  → Employee is likely to stay
```

---

# 🧹 Data Preprocessing

The preprocessing pipeline includes removing non-informative columns such as:

```text
EmployeeCount
StandardHours
Over18
EmployeeNumber
```

Categorical variables are encoded using different strategies depending on their nature.

### Binary Encoding

Used for binary categorical variables such as:

```text
Gender
OverTime
```

### Ordinal Encoding

Used for ordered categorical variables such as:

```text
BusinessTravel
```

### One-Hot Encoding

Used for nominal categorical variables such as:

```text
Department
EducationField
JobRole
MaritalStatus
```

---

# ⚖️ Handling Class Imbalance

Employee attrition is an imbalanced classification problem because the number of employees who leave is significantly smaller than the number who stay.

The project addresses this using:

```text
scale_pos_weight
```

during XGBoost training.

The dataset is also split using a **stratified train-test split** to preserve the original class distribution.

---

# 🤖 XGBoost Model

The project uses **XGBoost**, a gradient-boosting algorithm designed for efficient and accurate classification.

The baseline model is followed by hyperparameter optimization using:

```text
RandomizedSearchCV
```

with:

```text
50 iterations
5-fold cross-validation
ROC-AUC optimization
```

---

# 🎯 Decision Threshold Tuning

The default classification threshold is not always ideal for imbalanced datasets.

This project analyzes the **precision-recall curve** and selects a custom threshold of approximately:

```text
0.41
```

The purpose is to improve the model's ability to identify employees who are likely to leave.

---

# 📊 Model Performance

| Metric | Baseline | Tuned |
|--------|----------|-------|
| ROC-AUC | 0.758 | **0.763** |
| Precision (Attrition = Yes) | 0.46 | **0.61** |
| Recall (Attrition = Yes) | 0.45 | 0.43 |
| F1-Score (Attrition = Yes) | 0.45 | **0.50** |

The tuned model provides a higher precision and F1-score for the minority attrition class while maintaining a similar ROC-AUC score.

---

# 🔍 Important Features

Feature-importance analysis identifies several variables that contribute strongly to the model's predictions.

Some of the important features include:

```text
OverTime
JobLevel
JobRole
StockOptionLevel
Department
TotalWorkingYears
YearsWithCurrManager
MonthlyIncome
YearsInCurrentRole
```

These features are used by the model to identify patterns associated with employee attrition.

> Feature importance indicates which features the trained model relies on most for its predictions. It should not be interpreted as proof that a feature independently causes an employee to leave.

---

# 🌐 Web Application

The trained model is integrated into a web application using **Flask**.

Instead of requiring users to enter every field from the original dataset, the application asks for the most important employee attributes identified through feature-importance analysis.

### Input Features

The web application accepts:

```text
OverTime
Job Level
Job Role
Stock Option Level
Department
Total Working Years
Years With Current Manager
Monthly Income
Years In Current Role
Work Life Balance
Num Companies Worked
Education Field
```

### Output

The application returns:

```text
Prediction
Probability
Label
```

Example:

```json
{
    "prediction": 1,
    "probability": 0.62,
    "label": "Likely to Leave"
}
```

---

# 🔌 API Workflow

```text
User enters employee information
              ↓
       Frontend sends
       POST /predict
              ↓
       Flask receives data
              ↓
      Apply preprocessing
              ↓
      Align model features
              ↓
       XGBoost prediction
              ↓
      Apply decision threshold
              ↓
   Prediction + probability
              ↓
       Display result
```

---

# 🗂️ Project Structure

```text
Emplyoee-Attrition-Prediction/
│
├── backend/
│   ├── app.py
│   ├── xgb_attrition_model.pkl
│   ├── model_columns.pkl
│   ├── decision_threshold.pkl
│   └── nominal_cols.pkl
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── dataset/
│   └── Employee Attrition Dataset
│
├── code/
│   └── Machine learning / analysis code
│
└── README.md
```

---

# 🛠️ Technology Stack

| Technology | Purpose |
|------------|---------|
| **Python** | Machine learning |
| **Pandas** | Data manipulation |
| **NumPy** | Numerical computing |
| **Scikit-learn** | Preprocessing, evaluation & hyperparameter tuning |
| **XGBoost** | Classification model |
| **Flask** | Backend API |
| **HTML** | Frontend structure |
| **CSS** | Frontend styling |
| **JavaScript** | Frontend interaction |
| **Vercel** | Deployment |

---

# ⚙️ Installation

## 1. Clone the repository

```bash
git clone https://github.com/KhyathiNoothi/Emplyoee-Attrition-Prediction.git
cd Emplyoee-Attrition-Prediction
```

## 2. Create a virtual environment

```bash
python -m venv venv
```

### Windows

```bash
venv\Scripts\activate
```

### Linux / macOS

```bash
source venv/bin/activate
```

## 3. Install dependencies

Install the required Python packages:

```bash
pip install pandas numpy scikit-learn xgboost flask
```

---

# ▶️ Running the Application

Navigate to the backend directory:

```bash
cd backend
```

Run the Flask application:

```bash
python app.py
```

The application can then be accessed through the local server URL provided by Flask.

---

# 🌐 Live Demo

The project is deployed as a web application:

**[Employee Attrition Prediction – Live Demo](https://emplyoee-attrition-prediction.vercel.app/)**

---

# 🔮 Future Improvements

- Add employee authentication and role-based access.
- Improve the model using additional HR datasets.
- Add explainable AI techniques such as SHAP.
- Provide personalized explanations for individual predictions.
- Add interactive feature-importance visualizations.
- Add employee risk dashboards.
- Improve frontend design and responsiveness.
- Add automated model monitoring.
- Containerize the application using Docker.
- Add continuous integration and automated testing.

---

# 🎯 Project Highlights

```text
                  Employee Attrition Prediction
                              │
             ┌────────────────┼────────────────┐
             │                │                │
             ▼                ▼                ▼
       Data Analysis      XGBoost          Web App
             │                │                │
             ▼                ▼                ▼
       Preprocessing     Hyperparameter     Flask
             │              Tuning             │
             │                │                │
             └────────────────┼────────────────┘
                              │
                              ▼
                     Attrition Prediction
                              │
                    ┌─────────┴─────────┐
                    ▼                   ▼
              Likely to Leave     Likely to Stay
```

This project demonstrates an end-to-end machine learning workflow, from **raw employee data and preprocessing to model optimization, evaluation, and deployment as a web application**.

---

