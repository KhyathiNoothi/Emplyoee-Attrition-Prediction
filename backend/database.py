"""SQLite persistence layer for users, RBAC, prediction history, and audit logs."""

import json
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from werkzeug.security import check_password_hash, generate_password_hash

try:
    from .config import VALID_ROLES
except ImportError:
    from config import VALID_ROLES


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def get_connection(db_path: str) -> sqlite3.Connection:
    parent = os.path.dirname(os.path.abspath(db_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path: str) -> None:
    """Create database tables and seed default demo accounts if missing."""
    conn = get_connection(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                department TEXT NOT NULL DEFAULT 'Human Resources',
                role TEXT NOT NULL DEFAULT 'employee',
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                last_login_at TEXT
            );

            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                employee_ref TEXT,
                employee_name TEXT,
                department TEXT NOT NULL,
                job_role TEXT NOT NULL,
                overtime TEXT NOT NULL,
                monthly_income REAL NOT NULL,
                probability REAL NOT NULL,
                prediction INTEGER NOT NULL,
                risk_tier TEXT NOT NULL,
                label TEXT NOT NULL,
                top_driver TEXT,
                input_json TEXT NOT NULL,
                explanation_json TEXT NOT NULL,
                latency_ms REAL DEFAULT 0.0,
                actual_outcome TEXT,
                predicted_by_user_id INTEGER,
                is_sample INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (predicted_by_user_id) REFERENCES users (id) ON DELETE SET NULL
            );

            CREATE INDEX IF NOT EXISTS idx_predictions_created_at
                ON predictions (created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_predictions_dept
                ON predictions (department);
            CREATE INDEX IF NOT EXISTS idx_predictions_tier
                ON predictions (risk_tier);

            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                user_email TEXT,
                action TEXT NOT NULL,
                detail TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE SET NULL
            );
            """
        )

        # Seed demo accounts once (safe/idempotent via INSERT OR IGNORE)
        demo_users = [
            (
                os.environ.get("DEMO_ADMIN_EMAIL", "admin@attritionsense.local"),
                "System Administrator",
                "Human Resources",
                "admin",
                os.environ.get("DEMO_ADMIN_PASSWORD", "Admin@123"),
            ),
            (
                os.environ.get("DEMO_HR_EMAIL", "hr@attritionsense.local"),
                "Maya Kapoor",
                "Human Resources",
                "hr_manager",
                os.environ.get("DEMO_HR_PASSWORD", "HrManager@123"),
            ),
            (
                os.environ.get("DEMO_EMP_EMAIL", "employee@attritionsense.local"),
                "Alex Rivera",
                "Research & Development",
                "employee",
                os.environ.get("DEMO_EMP_PASSWORD", "Employee@123"),
            ),
        ]
        now = utc_now_iso()
        for email, full_name, department, role, password in demo_users:
            conn.execute(
                """
                INSERT OR IGNORE INTO users (email, full_name, department, role, password_hash, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (email.lower(), full_name, department, role, generate_password_hash(password), now),
            )
        conn.commit()
    finally:
        conn.close()


def serialize_user(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "email": row["email"],
        "full_name": row["full_name"],
        "department": row["department"],
        "role": row["role"],
        "created_at": row["created_at"],
        "last_login_at": row["last_login_at"],
    }


def get_user_by_id(db_path: str, user_id: int) -> Optional[Dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return serialize_user(row) if row else None
    finally:
        conn.close()


def get_user_by_email(db_path: str, email: str) -> Optional[sqlite3.Row]:
    conn = get_connection(db_path)
    try:
        return conn.execute(
            "SELECT * FROM users WHERE LOWER(email) = LOWER(?)", (email.strip(),)
        ).fetchone()
    finally:
        conn.close()


def authenticate_user(db_path: str, email: str, password: str) -> Optional[Dict[str, Any]]:
    row = get_user_by_email(db_path, email)
    if not row or not check_password_hash(row["password_hash"], password):
        return None
    conn = get_connection(db_path)
    try:
        now = utc_now_iso()
        conn.execute("UPDATE users SET last_login_at = ? WHERE id = ?", (now, row["id"]))
        conn.commit()
        updated = conn.execute("SELECT * FROM users WHERE id = ?", (row["id"],)).fetchone()
        return serialize_user(updated) if updated else None
    finally:
        conn.close()


def create_user(
    db_path: str,
    email: str,
    full_name: str,
    password: str,
    department: str = "Research & Development",
    role: str = "employee",
) -> Dict[str, Any]:
    if role not in VALID_ROLES:
        raise ValueError(f"Invalid role '{role}'. Expected one of {VALID_ROLES}.")
    clean_email = email.strip().lower()
    if not clean_email or "@" not in clean_email:
        raise ValueError("Please enter a valid email address.")
    if len(password) < 6:
        raise ValueError("Password must be at least 6 characters long.")
    if not full_name.strip():
        raise ValueError("Full name is required.")

    conn = get_connection(db_path)
    try:
        now = utc_now_iso()
        cur = conn.execute(
            """
            INSERT INTO users (email, full_name, department, role, password_hash, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                clean_email,
                full_name.strip(),
                department.strip() or "Research & Development",
                role,
                generate_password_hash(password),
                now,
            ),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM users WHERE id = ?", (cur.lastrowid,)).fetchone()
        return serialize_user(row)
    except sqlite3.IntegrityError as exc:
        raise ValueError("An account with this email already exists.") from exc
    finally:
        conn.close()


def list_users(db_path: str) -> List[Dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM users ORDER BY CASE role WHEN 'admin' THEN 1 WHEN 'hr_manager' THEN 2 ELSE 3 END, created_at DESC"
        ).fetchall()
        return [serialize_user(r) for r in rows]
    finally:
        conn.close()


def update_user_role(db_path: str, user_id: int, new_role: str) -> Optional[Dict[str, Any]]:
    if new_role not in VALID_ROLES:
        raise ValueError(f"Invalid role '{new_role}'.")
    conn = get_connection(db_path)
    try:
        cur = conn.execute("UPDATE users SET role = ? WHERE id = ?", (new_role, user_id))
        if cur.rowcount == 0:
            return None
        conn.commit()
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return serialize_user(row) if row else None
    finally:
        conn.close()


def log_audit(
    db_path: str,
    action: str,
    detail: str = "",
    user_id: Optional[int] = None,
    user_email: Optional[str] = None,
) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO audit_logs (user_id, user_email, action, detail, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (user_id, user_email, action, detail[:500], utc_now_iso()),
        )
        conn.commit()
    finally:
        conn.close()


def list_audit_logs(db_path: str, limit: int = 25) -> List[Dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT id, user_id, user_email, action, detail, created_at FROM audit_logs ORDER BY id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def save_prediction(
    db_path: str,
    employee_ref: Optional[str],
    employee_name: Optional[str],
    input_data: Dict[str, Any],
    result: Dict[str, Any],
    latency_ms: float = 0.0,
    predicted_by_user_id: Optional[int] = None,
    is_sample: bool = False,
) -> int:
    explanation = result.get("explanation", {})
    top_factors = explanation.get("top_risk_factors", [])
    top_driver = top_factors[0]["label"] if top_factors else None

    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO predictions (
                employee_ref, employee_name, department, job_role, overtime,
                monthly_income, probability, prediction, risk_tier, label,
                top_driver, input_json, explanation_json, latency_ms,
                predicted_by_user_id, is_sample, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                (employee_ref or "").strip() or None,
                (employee_name or "").strip() or None,
                str(input_data.get("Department", "Unknown")),
                str(input_data.get("JobRole", "Unknown")),
                str(input_data.get("OverTime", "No")),
                float(input_data.get("MonthlyIncome", 0)),
                float(result["probability"]),
                int(result["prediction"]),
                str(result["risk_tier"]),
                str(result["label"]),
                top_driver,
                json.dumps(input_data),
                json.dumps(explanation),
                round(float(latency_ms), 2),
                predicted_by_user_id,
                1 if is_sample else 0,
                utc_now_iso(),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def serialize_prediction(row: sqlite3.Row, include_details: bool = True) -> Dict[str, Any]:
    item: Dict[str, Any] = {
        "id": row["id"],
        "employee_ref": row["employee_ref"] or f"PRED-{row['id']:04d}",
        "employee_name": row["employee_name"] or "Unnamed Employee",
        "department": row["department"],
        "job_role": row["job_role"],
        "overtime": row["overtime"],
        "monthly_income": row["monthly_income"],
        "probability": row["probability"],
        "prediction": row["prediction"],
        "risk_tier": row["risk_tier"],
        "label": row["label"],
        "top_driver": row["top_driver"],
        "latency_ms": row["latency_ms"],
        "actual_outcome": row["actual_outcome"],
        "predicted_by_user_id": row["predicted_by_user_id"],
        "is_sample": bool(row["is_sample"]),
        "created_at": row["created_at"],
    }
    if include_details:
        item["input"] = json.loads(row["input_json"])
        item["explanation"] = json.loads(row["explanation_json"])
    return item


def count_predictions(db_path: str) -> int:
    conn = get_connection(db_path)
    try:
        return int(conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])
    finally:
        conn.close()


def list_predictions(
    db_path: str,
    department: Optional[str] = None,
    risk_tier: Optional[str] = None,
    search: Optional[str] = None,
    user_id: Optional[int] = None,
    include_samples: bool = True,
    limit: int = 200,
    include_details: bool = False,
) -> List[Dict[str, Any]]:
    clauses: List[str] = []
    params: List[Any] = []

    if department:
        clauses.append("department = ?")
        params.append(department)
    if risk_tier:
        clauses.append("risk_tier = ?")
        params.append(risk_tier)
    if not include_samples:
        clauses.append("is_sample = 0")
    if user_id is not None:
        clauses.append("predicted_by_user_id = ?")
        params.append(int(user_id))
    if search:
        like = f"%{search.strip()}%"
        clauses.append("(employee_name LIKE ? OR employee_ref LIKE ? OR job_role LIKE ? OR department LIKE ?)")
        params.extend([like, like, like, like])

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"SELECT * FROM predictions {where} ORDER BY id DESC LIMIT ?"
    params.append(int(limit))

    conn = get_connection(db_path)
    try:
        rows = conn.execute(sql, params).fetchall()
        return [serialize_prediction(r, include_details=include_details) for r in rows]
    finally:
        conn.close()


def get_prediction_by_id(db_path: str, pred_id: int) -> Optional[Dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT * FROM predictions WHERE id = ?", (int(pred_id),)).fetchone()
        return serialize_prediction(row, include_details=True) if row else None
    finally:
        conn.close()


def update_actual_outcome(db_path: str, pred_id: int, outcome: str) -> Optional[Dict[str, Any]]:
    if outcome not in ("Left", "Stayed"):
        raise ValueError("Outcome must be 'Left' or 'Stayed'.")
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            "UPDATE predictions SET actual_outcome = ? WHERE id = ?",
            (outcome, int(pred_id)),
        )
        if cur.rowcount == 0:
            return None
        conn.commit()
        row = conn.execute("SELECT * FROM predictions WHERE id = ?", (int(pred_id),)).fetchone()
        return serialize_prediction(row, include_details=True) if row else None
    finally:
        conn.close()


def delete_prediction(db_path: str, pred_id: int) -> bool:
    conn = get_connection(db_path)
    try:
        cur = conn.execute("DELETE FROM predictions WHERE id = ?", (int(pred_id),))
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def clear_sample_predictions(db_path: str) -> int:
    conn = get_connection(db_path)
    try:
        cur = conn.execute("DELETE FROM predictions WHERE is_sample = 1")
        conn.commit()
        return int(cur.rowcount)
    finally:
        conn.close()
