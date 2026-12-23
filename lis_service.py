"""
lis_service.py — Mock Laboratory Information System (LIS) service layer.

All reads/writes go through db.py.  When real ThinkLab LIS API access is
available, replace the internals of each method here without touching any
other file.

Public surface
──────────────
LISService
  .identify_patient(phone)           → patient dict or None
  .get_upcoming_appointments(pid)    → list[dict]
  .get_available_doctors(dept, session, date) → list[dict]
  .get_available_slots(doc_id, date) → list[str]
  .book_appointment(...)             → (success, appt|None, message_bn)
  .cancel_appointment(appt_id, pid, reason) → (success, message_bn)
  .reschedule_appointment(...)       → (success, appt|None, message_bn)
  .get_report_status(pid)            → list[dict]
  .get_test_info(query)              → list[dict]
  .get_test_by_id(test_id)           → dict or None
  .book_home_collection(...)         → (success, hc|None, message_bn)
  .get_all_departments()             → list[str]  (Bengali names)
  .get_doctors_for_department(dept)  → list[dict]
  .is_home_collection_free(amount)   → bool
  .calculate_home_collection_total(test_ids) → (total, is_free)
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timedelta
from typing import Any

import db

logger = logging.getLogger(__name__)

# Free home-collection threshold (INR)
HOME_COLLECTION_FREE_THRESHOLD = 500.0
HOME_COLLECTION_CHARGE = 100.0

# Minimum advance notice for cancellation (hours)
CANCELLATION_NOTICE_HOURS = 2

# ── Formatting helpers ────────────────────────────────────────────────────────

def _fmt_slot_bn(slot: str) -> str:
    """Convert '10:00 AM' → 'সকাল দশটা', etc. for Bengali speech."""
    mapping = {
        "08:00 AM": "সকাল আটটা",
        "08:30 AM": "সকাল সাড়ে আটটা",
        "09:00 AM": "সকাল নটা",
        "09:30 AM": "সকাল সাড়ে নটা",
        "10:00 AM": "সকাল দশটা",
        "10:30 AM": "সকাল সাড়ে দশটা",
        "11:00 AM": "সকাল এগারোটা",
        "11:30 AM": "সকাল সাড়ে এগারোটা",
        "12:00 PM": "দুপুর বারোটা",
        "02:00 PM": "দুপুর দুটো",
        "02:30 PM": "দুপুর আড়াইটা",
        "03:00 PM": "বিকেল তিনটা",
        "03:30 PM": "বিকেল সাড়ে তিনটা",
        "04:00 PM": "বিকেল চারটা",
        "04:30 PM": "বিকেল সাড়ে চারটা",
        "05:00 PM": "বিকেল পাঁচটা",
        "05:30 PM": "বিকেল সাড়ে পাঁচটা",
        "06:00 PM": "সন্ধ্যা ছয়টা",
    }
    return mapping.get(slot, slot)


def _fmt_date_bn(date_str: str) -> str:
    """Convert 'YYYY-MM-DD' → Bengali readable date."""
    try:
        d = datetime.strptime(date_str, "%Y-%m-%d")
        bn_months = {
            1: "জানুয়ারি", 2: "ফেব্রুয়ারি", 3: "মার্চ",
            4: "এপ্রিল", 5: "মে", 6: "জুন",
            7: "জুলাই", 8: "আগস্ট", 9: "সেপ্টেম্বর",
            10: "অক্টোবর", 11: "নভেম্বর", 12: "ডিসেম্বর",
        }
        bn_days = {
            "Monday": "সোমবার", "Tuesday": "মঙ্গলবার",
            "Wednesday": "বুধবার", "Thursday": "বৃহস্পতিবার",
            "Friday": "শুক্রবার", "Saturday": "শনিবার",
            "Sunday": "রবিবার",
        }
        day_name = bn_days.get(d.strftime("%A"), d.strftime("%A"))
        return f"{day_name}, {d.day} {bn_months[d.month]}"
    except Exception:
        return date_str


def _today() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def _date_after_days(n: int) -> str:
    return (datetime.now() + timedelta(days=n)).strftime("%Y-%m-%d")


# ── LISService ────────────────────────────────────────────────────────────────

class LISService:
    """Single entry-point for all LIS operations."""

    # ── Patient ───────────────────────────────────────────────────────────────

    @staticmethod
    def _normalize_phone(phone: str) -> str:
        """
        Reduce a phone number to bare digits so that '+91-62909-23609',
        '+916290923609', '0916290923609' and '916290923609' all compare equal.
        Keeps a leading 91 country code intact by comparing the last 10 digits.
        """
        digits = "".join(c for c in phone if c.isdigit())
        return digits[-10:] if len(digits) >= 10 else digits

    def identify_patient(self, phone: str) -> dict | None:
        """
        Look up a patient by phone number (format-tolerant).
        Returns None if not found or the patient has opted out.
        """
        if not phone:
            return None
        target = self._normalize_phone(phone)
        patient = db.get_patient_by_phone(phone)
        if patient is None:
            # Providers may deliver 'From' as +91XXXX / 0XXXX / 91XXXX — suffix match
            with db.get_db() as conn:
                rows = conn.execute(
                    "SELECT phone FROM patients WHERE consent_given = 1"
                ).fetchall()
            for row in rows:
                if self._normalize_phone(row["phone"]) == target:
                    patient = db.get_patient_by_phone(row["phone"])
                    break
        if patient and patient.get("opted_out"):
            logger.info("Patient %s has opted out of calls", phone)
            return None
        return patient

    def register_patient(self, data: dict) -> dict:
        """Create or update a patient record."""
        return db.upsert_patient(data)

    # ── Doctors ───────────────────────────────────────────────────────────────

    def get_all_departments(self) -> list[str]:
        """Return unique Bengali department names from active doctors."""
        doctors = db.get_all_doctors()
        seen: set[str] = set()
        result: list[str] = []
        for d in doctors:
            dept = d["department_bn"]
            if dept not in seen:
                seen.add(dept)
                result.append(dept)
        return result

    def get_doctors_for_department(
        self, department: str
    ) -> list[dict]:
        """Get doctors for a department (English or Bengali name)."""
        return db.get_doctors_by_department(department)

    def get_available_doctors(
        self,
        department: str | None = None,
        session: str | None = None,
        date: str | None = None,
    ) -> list[dict]:
        """
        Filter active doctors by department and/or session.
        If date is given, also filter by day of week.
        """
        doctors = (
            db.get_doctors_by_department(department)
            if department
            else db.get_all_doctors()
        )

        if session:
            doctors = [d for d in doctors if d["session"] == session]

        if date:
            try:
                day_abbr = datetime.strptime(date, "%Y-%m-%d").strftime("%a")
                doctors = [d for d in doctors if day_abbr in d.get("days", [])]
            except ValueError:
                pass

        return doctors

    def get_available_slots(
        self, doctor_id: str, date: str
    ) -> list[str]:
        return db.get_available_slots(doctor_id, date)

    def get_next_available_date(
        self, doctor_id: str, from_date: str | None = None
    ) -> str | None:
        """
        Find the next date (within 14 days) when this doctor has
        at least one free slot.
        """
        doctor = db.get_doctor_by_id(doctor_id)
        if not doctor:
            return None
        base = datetime.strptime(from_date or _today(), "%Y-%m-%d")
        for delta in range(1, 15):
            candidate = (base + timedelta(days=delta)).strftime("%Y-%m-%d")
            day_abbr = (base + timedelta(days=delta)).strftime("%a")
            if day_abbr not in doctor.get("days", []):
                continue
            free = db.get_available_slots(doctor_id, candidate)
            if free:
                return candidate
        return None

    # ── Appointments ──────────────────────────────────────────────────────────

    def get_upcoming_appointments(self, patient_id: str) -> list[dict]:
        """Return confirmed future appointments with enriched doctor info."""
        appts = db.get_appointments_for_patient(patient_id, status="confirmed")
        today = _today()
        result = []
        for a in appts:
            if a["appointment_date"] >= today:
                doctor = db.get_doctor_by_id(a["doctor_id"])
                a["doctor_name_bn"] = (
                    doctor["name_bn"] if doctor else a["doctor_id"]
                )
                a["department_bn"] = (
                    doctor["department_bn"] if doctor else ""
                )
                a["slot_bn"] = _fmt_slot_bn(a["slot"])
                a["date_bn"] = _fmt_date_bn(a["appointment_date"])
                result.append(a)
        return result

    def book_appointment(
        self,
        patient_id: str,
        doctor_id: str,
        appointment_date: str,
        slot: str,
        reason: str = "",
        call_id: str | None = None,
    ) -> tuple[bool, dict | None, str]:
        """
        Book an appointment.
        Returns (success, appointment_dict_or_None, bengali_message).
        """
        doctor = db.get_doctor_by_id(doctor_id)
        if not doctor:
            return False, None, "দুঃখিত, ডাক্তারের তথ্য পাওয়া যায়নি।"

        # Check day
        day_abbr = datetime.strptime(appointment_date, "%Y-%m-%d").strftime("%a")
        if day_abbr not in doctor.get("days", []):
            day_name = datetime.strptime(appointment_date, "%Y-%m-%d").strftime("%A")
            return (
                False,
                None,
                f"দুঃখিত, {doctor['name_bn']} {day_name} দিন বসেন না।",
            )

        # Check slot availability
        free_slots = db.get_available_slots(doctor_id, appointment_date)
        if slot not in free_slots:
            if free_slots:
                alts = " বা ".join(_fmt_slot_bn(s) for s in free_slots[:3])
                return (
                    False,
                    None,
                    f"দুঃখিত, {_fmt_slot_bn(slot)} স্লট ইতিমধ্যে বুক হয়ে গেছে। "
                    f"এই সময়গুলো পাওয়া যাচ্ছে: {alts}।",
                )
            return (
                False,
                None,
                f"দুঃখিত, {_fmt_date_bn(appointment_date)} তারিখে "
                f"{doctor['name_bn']}-এর কোনো স্লট পাওয়া যাচ্ছে না।",
            )

        appt = db.create_appointment(
            {
                "patient_id": patient_id,
                "doctor_id": doctor_id,
                "appointment_date": appointment_date,
                "slot": slot,
                "reason": reason,
                "booked_via": "voice",
                "call_id": call_id,
            }
        )

        date_bn = _fmt_date_bn(appointment_date)
        slot_bn = _fmt_slot_bn(slot)
        msg = (
            f"আপনার অ্যাপয়েন্টমেন্ট বুক হয়ে গেছে। "
            f"{doctor['name_bn']}, {date_bn}, {slot_bn}। "
            f"ডাক্তারের ফি {int(doctor.get('fee', 0))} টাকা। "
            f"আপনার বুকিং নম্বর হলো {appt['id']}।"
        )
        logger.info("Booked appointment %s for patient %s", appt["id"], patient_id)
        return True, appt, msg

    def cancel_appointment(
        self,
        appointment_id: str,
        patient_id: str,
        reason: str = "",
    ) -> tuple[bool, str]:
        """
        Cancel an appointment with ownership check and notice period validation.
        Returns (success, bengali_message).
        """
        appt = db.get_appointment_by_id(appointment_id)
        if not appt:
            return False, "দুঃখিত, এই বুকিং নম্বরটি পাওয়া যায়নি।"
        if appt["patient_id"] != patient_id:
            return False, "দুঃখিত, এই অ্যাপয়েন্টমেন্ট আপনার নামে নেই।"
        if appt["status"] in ("cancelled", "completed"):
            return False, "এই অ্যাপয়েন্টমেন্ট ইতিমধ্যে বাতিল বা সম্পন্ন হয়ে গেছে।"

        # Notice period check
        try:
            appt_dt_str = f"{appt['appointment_date']} {appt['slot']}"
            appt_dt = datetime.strptime(appt_dt_str, "%Y-%m-%d %I:%M %p")
            if (appt_dt - datetime.now()).total_seconds() < (
                CANCELLATION_NOTICE_HOURS * 3600
            ):
                return (
                    False,
                    f"দুঃখিত, অ্যাপয়েন্টমেন্টের {CANCELLATION_NOTICE_HOURS} ঘণ্টা আগে বাতিল করতে হবে।",
                )
        except ValueError:
            pass

        success = db.cancel_appointment(appointment_id, reason)
        if success:
            doctor = db.get_doctor_by_id(appt["doctor_id"])
            doc_name = doctor["name_bn"] if doctor else ""
            date_bn = _fmt_date_bn(appt["appointment_date"])
            slot_bn = _fmt_slot_bn(appt["slot"])
            msg = (
                f"{doc_name}-এর {date_bn}, {slot_bn}-এর অ্যাপয়েন্টমেন্ট "
                f"বাতিল করা হয়েছে।"
            )
            return True, msg
        return False, "বাতিল করতে সমস্যা হয়েছে। দয়া করে আবার চেষ্টা করুন।"

    def reschedule_appointment(
        self,
        appointment_id: str,
        patient_id: str,
        new_date: str,
        new_slot: str,
    ) -> tuple[bool, dict | None, str]:
        """
        Reschedule: cancel old slot, book new one.
        Returns (success, appointment_or_None, bengali_message).
        """
        appt = db.get_appointment_by_id(appointment_id)
        if not appt:
            return False, None, "দুঃখিত, এই বুকিং নম্বরটি পাওয়া যায়নি।"
        if appt["patient_id"] != patient_id:
            return False, None, "দুঃখিত, এই অ্যাপয়েন্টমেন্ট আপনার নামে নেই।"

        # Check new slot free
        free_slots = db.get_available_slots(appt["doctor_id"], new_date)
        if new_slot not in free_slots:
            if free_slots:
                alts = " বা ".join(_fmt_slot_bn(s) for s in free_slots[:3])
                return (
                    False,
                    None,
                    f"দুঃখিত, নতুন স্লট পাওয়া যাচ্ছে না। "
                    f"এই সময়গুলো খালি আছে: {alts}।",
                )
            return (
                False,
                None,
                f"দুঃখিত, {_fmt_date_bn(new_date)} তারিখে কোনো স্লট নেই।",
            )

        success = db.reschedule_appointment(appointment_id, new_date, new_slot)
        if success:
            doctor = db.get_doctor_by_id(appt["doctor_id"])
            doc_name = doctor["name_bn"] if doctor else ""
            msg = (
                f"আপনার অ্যাপয়েন্টমেন্ট পরিবর্তন হয়েছে। "
                f"{doc_name}, {_fmt_date_bn(new_date)}, {_fmt_slot_bn(new_slot)}।"
            )
            updated = db.get_appointment_by_id(appointment_id)
            return True, updated, msg
        return False, None, "পরিবর্তন করতে সমস্যা হয়েছে। দয়া করে আবার চেষ্টা করুন।"

    # ── Lab tests ─────────────────────────────────────────────────────────────

    def get_test_info(self, query: str) -> list[dict]:
        """Search tests by name (English or Bengali) or category."""
        return db.search_tests(query)

    def get_test_by_id(self, test_id: str) -> dict | None:
        return db.get_test_by_id(test_id)

    def get_all_tests(self) -> list[dict]:
        return db.get_all_tests()

    def describe_test_bn(self, test: dict) -> str:
        """Generate a Bengali spoken description of a test."""
        name = test.get("name_bn") or test.get("name", "")
        price = int(test.get("price", 0))
        fasting = test.get("fasting_hours", 0)
        turnaround = test.get("turnaround_hours", 24)
        desc = test.get("description_bn") or test.get("description", "")

        parts = [f"{name} পরীক্ষার দাম {price} টাকা।"]
        if fasting:
            parts.append(f"এই পরীক্ষার আগে {fasting} ঘণ্টা উপবাস করতে হবে।")
        else:
            parts.append("এই পরীক্ষার জন্য উপবাসের দরকার নেই।")
        if turnaround <= 6:
            parts.append(f"রিপোর্ট {turnaround} ঘণ্টার মধ্যে পাওয়া যাবে।")
        elif turnaround <= 24:
            parts.append("রিপোর্ট একই দিন বা পরের দিন পাওয়া যাবে।")
        else:
            parts.append(f"রিপোর্ট {turnaround // 24} দিনের মধ্যে পাওয়া যাবে।")
        if desc:
            parts.append(desc)
        return " ".join(parts)

    # ── Reports ───────────────────────────────────────────────────────────────

    def get_report_status(self, patient_id: str) -> list[dict]:
        """Return all reports for a patient with enriched status."""
        reports = db.get_reports_for_patient(patient_id)
        for r in reports:
            r["status_bn"] = self._report_status_bn(r["status"])
            r["date_bn"] = _fmt_date_bn(r["sample_date"]) if r.get("sample_date") else ""
        return reports

    def get_pending_reports(self, patient_id: str) -> list[dict]:
        reports = db.get_pending_reports(patient_id)
        for r in reports:
            r["status_bn"] = self._report_status_bn(r["status"])
        return reports

    @staticmethod
    def _report_status_bn(status: str) -> str:
        return {
            "pending": "প্রক্রিয়াধীন",
            "processing": "তৈরি হচ্ছে",
            "ready": "তৈরি, সংগ্রহ করুন",
            "delivered": "দেওয়া হয়ে গেছে",
        }.get(status, status)

    def summarise_reports_bn(self, patient_id: str) -> str:
        """Return a Bengali spoken summary of report statuses."""
        reports = self.get_report_status(patient_id)
        if not reports:
            return "আপনার কোনো পরীক্ষার রিপোর্ট এখনো নেই।"

        ready = [r for r in reports if r["status"] == "ready"]
        pending = [r for r in reports if r["status"] in ("pending", "processing")]

        parts: list[str] = []
        if ready:
            names = " এবং ".join(
                r.get("test_name_bn") or r.get("test_name", "") for r in ready
            )
            parts.append(f"{names} পরীক্ষার রিপোর্ট তৈরি হয়ে গেছে। ল্যাব থেকে সংগ্রহ করতে পারেন।")
        if pending:
            names = " এবং ".join(
                r.get("test_name_bn") or r.get("test_name", "") for r in pending
            )
            parts.append(f"{names} পরীক্ষার রিপোর্ট এখনো প্রক্রিয়াধীন।")
        return " ".join(parts)

    # ── Home sample collection ────────────────────────────────────────────────

    def calculate_home_collection_total(
        self, test_ids: list[str]
    ) -> tuple[float, bool]:
        """
        Returns (total_amount, is_free_collection).
        Collection is free when total >= threshold.
        """
        total = 0.0
        for tid in test_ids:
            test = db.get_test_by_id(tid)
            if test:
                total += test.get("price", 0.0)
        is_free = total >= HOME_COLLECTION_FREE_THRESHOLD
        return total, is_free

    def is_home_collection_free(self, amount: float) -> bool:
        return amount >= HOME_COLLECTION_FREE_THRESHOLD

    def book_home_collection(
        self,
        patient_id: str,
        test_ids: list[str],
        collection_date: str,
        collection_slot: str,
        address: str,
        call_id: str | None = None,
    ) -> tuple[bool, dict | None, str]:
        """
        Book a home sample collection.
        Returns (success, hc_dict_or_None, bengali_message).
        """
        if not test_ids:
            return False, None, "কোনো পরীক্ষা নির্বাচন করা হয়নি।"

        # Validate collection slot (7 AM – 12 PM)
        allowed_slots = [
            "07:00 AM", "07:30 AM", "08:00 AM", "08:30 AM",
            "09:00 AM", "09:30 AM", "10:00 AM", "10:30 AM",
            "11:00 AM", "11:30 AM", "12:00 PM",
        ]
        if collection_slot not in allowed_slots:
            return (
                False,
                None,
                "বাড়িতে নমুনা সংগ্রহ সকাল ৭টা থেকে দুপুর ১২টার মধ্যে হয়।",
            )

        # Date must be tomorrow or later
        try:
            coll_dt = datetime.strptime(collection_date, "%Y-%m-%d")
            if coll_dt.date() <= datetime.now().date():
                return (
                    False,
                    None,
                    "বাড়িতে নমুনা সংগ্রহের জন্য কমপক্ষে এক দিন আগে বুক করতে হবে।",
                )
        except ValueError:
            return False, None, "তারিখের ফরম্যাট সঠিক নয়।"

        total, is_free = self.calculate_home_collection_total(test_ids)
        charge = 0.0 if is_free else HOME_COLLECTION_CHARGE

        hc = db.create_home_collection(
            {
                "patient_id": patient_id,
                "test_ids": test_ids,
                "collection_date": collection_date,
                "collection_slot": collection_slot,
                "address": address,
                "total_amount": total + charge,
                "is_free_collection": is_free,
                "call_id": call_id,
            }
        )

        date_bn = _fmt_date_bn(collection_date)
        slot_bn = _fmt_slot_bn(collection_slot)
        charge_msg = (
            "বাড়িতে নমুনা সংগ্রহ বিনামূল্যে হবে।"
            if is_free
            else f"বাড়িতে সংগ্রহের জন্য {int(charge)} টাকা অতিরিক্ত লাগবে।"
        )
        msg = (
            f"বাড়িতে নমুনা সংগ্রহ বুক হয়ে গেছে। "
            f"{date_bn}, {slot_bn}-এ আমাদের প্রতিনিধি আসবেন। "
            f"{charge_msg} বুকিং নম্বর: {hc['id']}।"
        )
        return True, hc, msg

    # ── Reminder / outbound helpers ───────────────────────────────────────────

    def get_appointments_due_for_reminder(
        self, reminder_hours_before: int = 24
    ) -> list[dict]:
        """
        Return confirmed appointments whose date is exactly
        `reminder_hours_before` hours away (±30 min window).
        """
        target_date = _date_after_days(reminder_hours_before // 24)
        return db.get_appointments_for_reminder(target_date)

    def mark_reminder_sent(self, appointment_id: str) -> None:
        db.mark_reminder_sent(appointment_id)

    # ── Escalation ────────────────────────────────────────────────────────────

    ESCALATION_KEYWORDS = [
        "chest pain", "বুকে ব্যথা", "শ্বাস নিতে পারছি না",
        "unconscious", "অজ্ঞান", "emergency", "জরুরি",
        "stroke", "স্ট্রোক", "heart attack", "হার্ট অ্যাটাক",
        "severe pain", "তীব্র ব্যথা", "bleeding", "রক্তপাত",
    ]

    def should_escalate(self, text: str) -> bool:
        t = text.lower()
        return any(kw.lower() in t for kw in self.ESCALATION_KEYWORDS)

    # ── Convenience summary for Gemini context ────────────────────────────────

    def build_patient_context(self, patient_id: str) -> dict[str, Any]:
        """
        Build a compact context dict that gets injected into the LLM prompt.
        Contains upcoming appointments, pending reports, and patient info.
        """
        patient = db.get_patient_by_id(patient_id)
        if not patient:
            return {}

        upcoming = self.get_upcoming_appointments(patient_id)
        pending_reports = self.get_pending_reports(patient_id)

        return {
            "patient_name_bn": patient.get("name_bn") or patient.get("name", ""),
            "upcoming_appointments": [
                {
                    "id": a["id"],
                    "doctor": a.get("doctor_name_bn", ""),
                    "department": a.get("department_bn", ""),
                    "date": a.get("date_bn", ""),
                    "slot": a.get("slot_bn", ""),
                }
                for a in upcoming[:3]
            ],
            "pending_reports": [
                {
                    "test": r.get("test_name_bn") or r.get("test_name", ""),
                    "status": r.get("status_bn", ""),
                }
                for r in pending_reports[:3]
            ],
        }
