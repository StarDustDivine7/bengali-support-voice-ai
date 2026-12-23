"""
db.py — SQLite schema, connection management, and ORM-style helpers.

Tables:
  patients        — registered patients
  doctors         — doctor profiles
  appointments    — bookings (pending / confirmed / cancelled / completed)
  lab_tests       — test catalogue
  reports         — test reports with status
  home_collections — home sample collection requests
  call_logs       — every inbound/outbound call
  conversation_turns — per-turn transcript inside a call
  action_logs     — structured actions taken by the bot (book/cancel/escalate…)
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Generator

from config import settings

logger = logging.getLogger(__name__)

# ── Connection ────────────────────────────────────────────────────────────────

def _get_connection() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(settings.database_path), exist_ok=True)
    conn = sqlite3.connect(
        settings.database_path,
        check_same_thread=False,
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


@contextmanager
def get_db() -> Generator[sqlite3.Connection, None, None]:
    conn = _get_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ── Schema ────────────────────────────────────────────────────────────────────

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS patients (
    id              TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    name_bn         TEXT,
    phone           TEXT UNIQUE NOT NULL,
    age             INTEGER,
    gender          TEXT,
    address         TEXT,
    email           TEXT,
    consent_given   INTEGER DEFAULT 1,
    opted_out       INTEGER DEFAULT 0,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS doctors (
    id              TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    name_bn         TEXT NOT NULL,
    department      TEXT NOT NULL,
    department_bn   TEXT NOT NULL,
    session         TEXT NOT NULL,          -- 'morning' | 'afternoon' | 'evening'
    days            TEXT NOT NULL,          -- JSON array e.g. ["Mon","Tue"]
    slots           TEXT NOT NULL,          -- JSON array e.g. ["10:00 AM","11:00 AM"]
    fee             REAL DEFAULT 0.0,
    is_active       INTEGER DEFAULT 1,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS lab_tests (
    id              TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    name_bn         TEXT,
    category        TEXT,
    price           REAL NOT NULL,
    fasting_hours   INTEGER DEFAULT 0,
    turnaround_hours INTEGER DEFAULT 24,
    sample_type     TEXT DEFAULT 'blood',
    description     TEXT,
    description_bn  TEXT,
    is_active       INTEGER DEFAULT 1,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS appointments (
    id              TEXT PRIMARY KEY,
    patient_id      TEXT NOT NULL REFERENCES patients(id),
    doctor_id       TEXT NOT NULL REFERENCES doctors(id),
    appointment_date TEXT NOT NULL,         -- YYYY-MM-DD
    slot            TEXT NOT NULL,          -- e.g. "10:00 AM"
    status          TEXT DEFAULT 'confirmed', -- confirmed|cancelled|completed|no_show
    reason          TEXT,
    notes           TEXT,
    reminder_sent   INTEGER DEFAULT 0,
    booked_via      TEXT DEFAULT 'voice',   -- voice|web|admin
    call_id         TEXT,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS reports (
    id              TEXT PRIMARY KEY,
    patient_id      TEXT NOT NULL REFERENCES patients(id),
    test_id         TEXT NOT NULL REFERENCES lab_tests(id),
    sample_date     TEXT NOT NULL,          -- YYYY-MM-DD
    report_date     TEXT,                   -- YYYY-MM-DD, NULL if pending
    status          TEXT DEFAULT 'pending', -- pending|processing|ready|delivered
    result_summary  TEXT,
    report_url      TEXT,
    collected_by    TEXT,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS home_collections (
    id              TEXT PRIMARY KEY,
    patient_id      TEXT NOT NULL REFERENCES patients(id),
    test_ids        TEXT NOT NULL,          -- JSON array of test IDs
    collection_date TEXT NOT NULL,          -- YYYY-MM-DD
    collection_slot TEXT NOT NULL,          -- e.g. "08:00 AM"
    address         TEXT NOT NULL,
    status          TEXT DEFAULT 'scheduled', -- scheduled|collected|cancelled
    total_amount    REAL DEFAULT 0.0,
    is_free_collection INTEGER DEFAULT 0,
    call_id         TEXT,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS call_logs (
    id              TEXT PRIMARY KEY,
    call_sid        TEXT UNIQUE,            -- provider call SID (Twilio)
    direction       TEXT NOT NULL,          -- inbound|outbound
    patient_phone   TEXT,
    patient_id      TEXT REFERENCES patients(id),
    started_at      TIMESTAMP,
    ended_at        TIMESTAMP,
    duration_secs   INTEGER,
    status          TEXT DEFAULT 'in_progress', -- in_progress|completed|failed|escalated
    escalated       INTEGER DEFAULT 0,
    escalation_reason TEXT,
    summary         TEXT,                   -- LLM-generated call summary
    recording_url   TEXT,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS conversation_turns (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    call_id         TEXT NOT NULL REFERENCES call_logs(id),
    turn_index      INTEGER NOT NULL,
    role            TEXT NOT NULL,          -- 'user' | 'assistant'
    text            TEXT NOT NULL,
    detected_intent TEXT,
    language        TEXT DEFAULT 'bn',
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS action_logs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    call_id         TEXT NOT NULL REFERENCES call_logs(id),
    action_type     TEXT NOT NULL,
    -- e.g. book_appointment|cancel_appointment|reschedule|query_report
    --      query_test|book_home_collection|escalate|reminder_sent
    payload         TEXT,                   -- JSON dict of action details
    success         INTEGER DEFAULT 1,
    error_message   TEXT,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_appointments_patient ON appointments(patient_id);
CREATE INDEX IF NOT EXISTS idx_appointments_doctor  ON appointments(doctor_id);
CREATE INDEX IF NOT EXISTS idx_appointments_date    ON appointments(appointment_date);
CREATE INDEX IF NOT EXISTS idx_reports_patient      ON reports(patient_id);
CREATE INDEX IF NOT EXISTS idx_call_logs_phone      ON call_logs(patient_phone);
CREATE INDEX IF NOT EXISTS idx_turns_call           ON conversation_turns(call_id);
CREATE INDEX IF NOT EXISTS idx_actions_call         ON action_logs(call_id);
"""


def init_db() -> None:
    """Create all tables and indexes. Safe to call multiple times."""
    with get_db() as conn:
        conn.executescript(SCHEMA_SQL)
    logger.info("Database initialised at %s", settings.database_path)


# ── Generic helpers ───────────────────────────────────────────────────────────

def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row else None


def _rows_to_list(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(r) for r in rows]


# ── Patient CRUD ──────────────────────────────────────────────────────────────

def get_patient_by_phone(phone: str) -> dict | None:
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM patients WHERE phone = ?", (phone,)
        ).fetchone()
    return _row_to_dict(row)


def get_patient_by_id(patient_id: str) -> dict | None:
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM patients WHERE id = ?", (patient_id,)
        ).fetchone()
    return _row_to_dict(row)


def upsert_patient(data: dict) -> dict:
    """Insert or update a patient record keyed by id, then phone."""
    now = datetime.utcnow().isoformat()
    with get_db() as conn:
        # 1. Match by explicit id (seed data) — update phone/name fields
        by_id = None
        if data.get("id"):
            by_id = conn.execute(
                "SELECT id, phone FROM patients WHERE id = ?", (data["id"],)
            ).fetchone()
        if by_id:
            pid = by_id["id"]
            conn.execute(
                """UPDATE patients SET name=?, name_bn=?, phone=?, age=?,
                   gender=?, address=?, email=?, consent_given=?, opted_out=?,
                   updated_at=? WHERE id=?""",
                (
                    data.get("name"),
                    data.get("name_bn"),
                    data.get("phone", by_id["phone"]),
                    data.get("age"),
                    data.get("gender"),
                    data.get("address"),
                    data.get("email"),
                    int(data.get("consent_given", 1)),
                    int(data.get("opted_out", 0)),
                    now,
                    pid,
                ),
            )
            return_dict_id = pid
        else:
            # 2. Match by phone — update the existing row
            by_phone = conn.execute(
                "SELECT id FROM patients WHERE phone = ?", (data["phone"],)
            ).fetchone()
            if by_phone:
                pid = by_phone["id"]
                conn.execute(
                    """UPDATE patients SET name=?, name_bn=?, age=?, gender=?,
                       address=?, email=?, updated_at=? WHERE phone=?""",
                    (
                        data.get("name"),
                        data.get("name_bn"),
                        data.get("age"),
                        data.get("gender"),
                        data.get("address"),
                        data.get("email"),
                        now,
                        data["phone"],
                    ),
                )
                return_dict_id = pid
            else:
                # 3. Insert new row
                pid = data.get("id") or f"PAT{int(datetime.utcnow().timestamp()*1000)}"
                conn.execute(
                    """INSERT INTO patients
                       (id, name, name_bn, phone, age, gender, address, email,
                        consent_given, opted_out, created_at, updated_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        pid,
                        data.get("name", ""),
                        data.get("name_bn", ""),
                        data["phone"],
                        data.get("age"),
                        data.get("gender"),
                        data.get("address", ""),
                        data.get("email", ""),
                        int(data.get("consent_given", 1)),
                        int(data.get("opted_out", 0)),
                        now,
                        now,
                    ),
                )
                return_dict_id = pid
    patient = get_patient_by_id(return_dict_id)  # type: ignore[return-value]
    if patient:
        _sync_patient_json(patient)
    return patient


_patient_json_lock = threading.Lock()


def _sync_patient_json(patient: dict) -> None:
    """Persist upserted patient record back to settings.patients_data_path."""
    path = settings.patients_data_path
    if not path:
        return
    with _patient_json_lock:
        try:
            records: list[dict] = []
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    records = json.load(f)
            idx = next(
                (i for i, r in enumerate(records)
                 if r.get("id") == patient.get("id") or r.get("phone") == patient.get("phone")),
                None,
            )
            if idx is not None:
                records[idx] = {**records[idx], **patient}
            else:
                records.append(patient)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(records, f, indent=2, ensure_ascii=False)
        except Exception as exc:
            logger.warning("Failed to sync patient to %s: %s", path, exc)


# ── Doctor queries ────────────────────────────────────────────────────────────

def get_all_doctors(active_only: bool = True) -> list[dict]:
    q = "SELECT * FROM doctors"
    if active_only:
        q += " WHERE is_active = 1"
    with get_db() as conn:
        rows = conn.execute(q).fetchall()
    result = _rows_to_list(rows)
    for d in result:
        d["days"] = json.loads(d["days"])
        d["slots"] = json.loads(d["slots"])
    return result


def get_doctor_by_id(doctor_id: str) -> dict | None:
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM doctors WHERE id = ?", (doctor_id,)
        ).fetchone()
    if not row:
        return None
    d = dict(row)
    d["days"] = json.loads(d["days"])
    d["slots"] = json.loads(d["slots"])
    return d


def get_doctors_by_department(department: str) -> list[dict]:
    with get_db() as conn:
        rows = conn.execute(
            """SELECT * FROM doctors
               WHERE (LOWER(department) = LOWER(?) OR department_bn = ?)
               AND is_active = 1""",
            (department, department),
        ).fetchall()
    result = _rows_to_list(rows)
    for d in result:
        d["days"] = json.loads(d["days"])
        d["slots"] = json.loads(d["slots"])
    return result


def get_available_slots(doctor_id: str, date: str) -> list[str]:
    """Return slots not already booked for a doctor on a given date."""
    doctor = get_doctor_by_id(doctor_id)
    if not doctor:
        return []
    all_slots: list[str] = doctor["slots"]
    with get_db() as conn:
        booked = conn.execute(
            """SELECT slot FROM appointments
               WHERE doctor_id = ? AND appointment_date = ?
               AND status IN ('confirmed','pending')""",
            (doctor_id, date),
        ).fetchall()
    booked_slots = {r["slot"] for r in booked}
    return [s for s in all_slots if s not in booked_slots]


# ── Lab test queries ──────────────────────────────────────────────────────────

def get_all_tests(active_only: bool = True) -> list[dict]:
    q = "SELECT * FROM lab_tests"
    if active_only:
        q += " WHERE is_active = 1"
    with get_db() as conn:
        return _rows_to_list(conn.execute(q).fetchall())


def get_test_by_id(test_id: str) -> dict | None:
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM lab_tests WHERE id = ?", (test_id,)
        ).fetchone()
    return _row_to_dict(row)


def search_tests(query: str) -> list[dict]:
    pat = f"%{query}%"
    with get_db() as conn:
        rows = conn.execute(
            """SELECT * FROM lab_tests
               WHERE (LOWER(name) LIKE LOWER(?) OR name_bn LIKE ? OR category LIKE ?)
               AND is_active = 1""",
            (pat, pat, pat),
        ).fetchall()
    return _rows_to_list(rows)


# ── Appointment CRUD ──────────────────────────────────────────────────────────

def create_appointment(data: dict) -> dict:
    now = datetime.utcnow().isoformat()
    appt_id = data.get("id") or f"APT{int(datetime.utcnow().timestamp()*1000)}"
    with get_db() as conn:
        conn.execute(
            """INSERT INTO appointments
               (id, patient_id, doctor_id, appointment_date, slot, status,
                reason, notes, booked_via, call_id, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                appt_id,
                data["patient_id"],
                data["doctor_id"],
                data["appointment_date"],
                data["slot"],
                data.get("status", "confirmed"),
                data.get("reason", ""),
                data.get("notes", ""),
                data.get("booked_via", "voice"),
                data.get("call_id"),
                now,
                now,
            ),
        )
    return get_appointment_by_id(appt_id)  # type: ignore[return-value]


def get_appointment_by_id(appt_id: str) -> dict | None:
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM appointments WHERE id = ?", (appt_id,)
        ).fetchone()
    return _row_to_dict(row)


def get_appointments_for_patient(
    patient_id: str, status: str | None = None
) -> list[dict]:
    q = "SELECT * FROM appointments WHERE patient_id = ?"
    params: list = [patient_id]
    if status:
        q += " AND status = ?"
        params.append(status)
    q += " ORDER BY appointment_date DESC, slot ASC"
    with get_db() as conn:
        return _rows_to_list(conn.execute(q, params).fetchall())


def cancel_appointment(appt_id: str, reason: str = "") -> bool:
    now = datetime.utcnow().isoformat()
    with get_db() as conn:
        cur = conn.execute(
            """UPDATE appointments SET status='cancelled', notes=?, updated_at=?
               WHERE id = ? AND status NOT IN ('cancelled','completed')""",
            (reason, now, appt_id),
        )
    return cur.rowcount > 0


def reschedule_appointment(
    appt_id: str, new_date: str, new_slot: str
) -> bool:
    now = datetime.utcnow().isoformat()
    with get_db() as conn:
        cur = conn.execute(
            """UPDATE appointments
               SET appointment_date=?, slot=?, status='confirmed', updated_at=?
               WHERE id = ? AND status NOT IN ('cancelled','completed')""",
            (new_date, new_slot, now, appt_id),
        )
    return cur.rowcount > 0


def get_appointments_for_reminder(date: str) -> list[dict]:
    """Appointments on `date` that have not had a reminder sent."""
    with get_db() as conn:
        rows = conn.execute(
            """SELECT a.*, p.phone as patient_phone, p.name as patient_name,
                      d.name_bn as doctor_name_bn
               FROM appointments a
               JOIN patients p ON a.patient_id = p.id
               JOIN doctors  d ON a.doctor_id  = d.id
               WHERE a.appointment_date = ?
                 AND a.status = 'confirmed'
                 AND a.reminder_sent = 0
                 AND p.opted_out = 0""",
            (date,),
        ).fetchall()
    return _rows_to_list(rows)


def get_appointments_around_now(
    days_back: int = 0, days_forward: int = 1
) -> list[dict]:
    """
    Confirmed, reminder-pending appointments dated between
    today-days_back and today+days_forward, joined with patient and doctor
    context (patient_phone, patient_name(_bn), doctor_name_bn).

    Used by phone_call_service.ReminderEngine, which filters these rows
    down to bookings whose own start timestamp is ~1 hour away.
    """
    from datetime import datetime as _dt, timedelta as _td
    start = (_dt.now() - _td(days=days_back)).strftime("%Y-%m-%d")
    end = (_dt.now() + _td(days=days_forward)).strftime("%Y-%m-%d")
    with get_db() as conn:
        rows = conn.execute(
            """SELECT a.id, a.patient_id, a.doctor_id, a.appointment_date,
                      a.slot, a.status, a.reminder_sent,
                      p.phone as patient_phone, p.name as patient_name,
                      p.name_bn as patient_name_bn, p.opted_out,
                      d.name_bn as doctor_name_bn, d.department_bn
               FROM appointments a
               JOIN patients p ON a.patient_id = p.id
               JOIN doctors  d ON a.doctor_id  = d.id
               WHERE a.appointment_date BETWEEN ? AND ?
                 AND a.status = 'confirmed'
                 AND a.reminder_sent = 0
                 AND p.opted_out = 0""",
            (start, end),
        ).fetchall()
    return _rows_to_list(rows)


def mark_reminder_sent(appt_id: str) -> None:
    with get_db() as conn:
        conn.execute(
            "UPDATE appointments SET reminder_sent=1 WHERE id=?", (appt_id,)
        )


# ── Report queries ────────────────────────────────────────────────────────────

def get_reports_for_patient(patient_id: str) -> list[dict]:
    with get_db() as conn:
        rows = conn.execute(
            """SELECT r.*, t.name as test_name, t.name_bn as test_name_bn
               FROM reports r
               JOIN lab_tests t ON r.test_id = t.id
               WHERE r.patient_id = ?
               ORDER BY r.sample_date DESC""",
            (patient_id,),
        ).fetchall()
    return _rows_to_list(rows)


def get_pending_reports(patient_id: str) -> list[dict]:
    with get_db() as conn:
        rows = conn.execute(
            """SELECT r.*, t.name as test_name, t.name_bn as test_name_bn
               FROM reports r
               JOIN lab_tests t ON r.test_id = t.id
               WHERE r.patient_id = ? AND r.status IN ('pending','processing')
               ORDER BY r.sample_date DESC""",
            (patient_id,),
        ).fetchall()
    return _rows_to_list(rows)


# ── Home collection ───────────────────────────────────────────────────────────

def create_home_collection(data: dict) -> dict:
    now = datetime.utcnow().isoformat()
    hc_id = data.get("id") or f"HC{int(datetime.utcnow().timestamp()*1000)}"
    with get_db() as conn:
        conn.execute(
            """INSERT INTO home_collections
               (id, patient_id, test_ids, collection_date, collection_slot,
                address, status, total_amount, is_free_collection,
                call_id, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                hc_id,
                data["patient_id"],
                json.dumps(data.get("test_ids", [])),
                data["collection_date"],
                data["collection_slot"],
                data["address"],
                data.get("status", "scheduled"),
                data.get("total_amount", 0.0),
                int(data.get("is_free_collection", 0)),
                data.get("call_id"),
                now,
                now,
            ),
        )
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM home_collections WHERE id = ?", (hc_id,)
        ).fetchone()
    return _row_to_dict(row)  # type: ignore[return-value]


# ── Call log CRUD ─────────────────────────────────────────────────────────────

def create_call_log(data: dict) -> dict:
    now = datetime.utcnow().isoformat()
    with get_db() as conn:
        conn.execute(
            """INSERT INTO call_logs
               (id, call_sid, direction, patient_phone, patient_id,
                started_at, status, created_at)
               VALUES (?,?,?,?,?,?,?,?)""",
            (
                data["id"],
                data.get("call_sid"),
                data.get("direction", "inbound"),
                data.get("patient_phone"),
                data.get("patient_id"),
                now,
                "in_progress",
                now,
            ),
        )
    return _get_call_log(data["id"])  # type: ignore[return-value]


def _get_call_log(call_id: str) -> dict | None:
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM call_logs WHERE id = ?", (call_id,)
        ).fetchone()
    return _row_to_dict(row)


def close_call_log(
    call_id: str,
    status: str = "completed",
    summary: str = "",
    escalated: bool = False,
    escalation_reason: str = "",
    duration_secs: int = 0,
) -> None:
    now = datetime.utcnow().isoformat()
    with get_db() as conn:
        conn.execute(
            """UPDATE call_logs
               SET status=?, ended_at=?, duration_secs=?, summary=?,
                   escalated=?, escalation_reason=?
               WHERE id=?""",
            (
                status,
                now,
                duration_secs,
                summary,
                int(escalated),
                escalation_reason,
                call_id,
            ),
        )


# ── Conversation turns ────────────────────────────────────────────────────────

def save_turn(
    call_id: str,
    turn_index: int,
    role: str,
    text: str,
    intent: str = "",
    language: str = "bn",
) -> None:
    if not settings.transcript_storage_enabled:
        return
    with get_db() as conn:
        conn.execute(
            """INSERT INTO conversation_turns
               (call_id, turn_index, role, text, detected_intent, language)
               VALUES (?,?,?,?,?,?)""",
            (call_id, turn_index, role, text, intent, language),
        )


def get_turns_for_call(call_id: str) -> list[dict]:
    with get_db() as conn:
        rows = conn.execute(
            """SELECT * FROM conversation_turns
               WHERE call_id = ? ORDER BY turn_index ASC""",
            (call_id,),
        ).fetchall()
    return _rows_to_list(rows)


# ── Action logs ───────────────────────────────────────────────────────────────

def log_action(
    call_id: str,
    action_type: str,
    payload: dict | None = None,
    success: bool = True,
    error_message: str = "",
) -> None:
    with get_db() as conn:
        conn.execute(
            """INSERT INTO action_logs
               (call_id, action_type, payload, success, error_message)
               VALUES (?,?,?,?,?)""",
            (
                call_id,
                action_type,
                json.dumps(payload or {}),
                int(success),
                error_message,
            ),
        )


def get_actions_for_call(call_id: str) -> list[dict]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM action_logs WHERE call_id = ? ORDER BY id ASC",
            (call_id,),
        ).fetchall()
    result = _rows_to_list(rows)
    for a in result:
        try:
            a["payload"] = json.loads(a["payload"])
        except Exception:
            pass
    return result


# ── Seed helpers ──────────────────────────────────────────────────────────────

def seed_doctors(doctors: list[dict]) -> None:
    """Idempotently insert doctors from JSON data."""
    with get_db() as conn:
        for d in doctors:
            existing = conn.execute(
                "SELECT id FROM doctors WHERE id = ?", (d["id"],)
            ).fetchone()
            if not existing:
                conn.execute(
                    """INSERT INTO doctors
                       (id, name, name_bn, department, department_bn,
                        session, days, slots, fee, is_active)
                       VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    (
                        d["id"],
                        d["name"],
                        d["name_bn"],
                        d["department"],
                        d["department_bn"],
                        d["session"],
                        json.dumps(d.get("days", [])),
                        json.dumps(d.get("slots", [])),
                        d.get("fee", 0.0),
                        1,
                    ),
                )
    logger.info("Seeded %d doctors", len(doctors))


def seed_lab_tests(tests: list[dict]) -> None:
    """Idempotently insert lab tests from JSON data."""
    with get_db() as conn:
        for t in tests:
            existing = conn.execute(
                "SELECT id FROM lab_tests WHERE id = ?", (t["id"],)
            ).fetchone()
            if not existing:
                conn.execute(
                    """INSERT INTO lab_tests
                       (id, name, name_bn, category, price, fasting_hours,
                        turnaround_hours, sample_type, description,
                        description_bn, is_active)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        t["id"],
                        t["name"],
                        t.get("name_bn", ""),
                        t.get("category", ""),
                        t["price"],
                        t.get("fasting_hours", 0),
                        t.get("turnaround_hours", 24),
                        t.get("sample_type", "blood"),
                        t.get("description", ""),
                        t.get("description_bn", ""),
                        1,
                    ),
                )
    logger.info("Seeded %d lab tests", len(tests))


def seed_patients(patients: list[dict]) -> None:
    """Idempotently insert patients from JSON data."""
    for p in patients:
        upsert_patient(p)
    logger.info("Seeded %d patients", len(patients))
