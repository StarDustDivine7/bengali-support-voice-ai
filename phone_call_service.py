# """
# phone_call_service.py — The single real-phone-call service for ThinkLab.

# Everything telephony lives in THIS ONE FILE:

#   1. Twilio REST client        — place outbound calls
#   2. TwiML builders            — speech <Gather> with a nested <Play> prompt
#                                  (barge-in) / hangup
#   3. Reminder engine           — timestamp-precise appointment reminders
#      • Polls the appointments table every REMINDER_POLL_SECONDS.
#      • For each CONFIRMED appointment whose start instant
#        (appointment_date + slot) falls inside the window
#        [now + REMINDER_MINUTES_BEFORE - tolerance, now + REMINDER_MINUTES_BEFORE + tolerance]
#        — i.e. exactly ~1 hour before the booking's own timestamp —
#        it places one outbound Twilio call to the patient and marks
#        reminder_sent so it never double-calls.
#   4. Personalised greeting     — mentions patient name (e.g. দেবব্রত দত্ত),
#      doctor, date and slot; the full Bengali conversation then continues
#      through the existing agent (STT → intent → Gemini → LIS → ElevenLabs).

# Swapping providers later = rewrite only this file.  Nothing else in the
# codebase imports Twilio; telephony.py imports only this module's names:
#   build_gather_response / build_hangup_response / make_call /
#   download_recording / public_audio_url / public_webhook_url /
#   start_reminder_loop / call_patient / reminder_greeting_for.

# Env required (see .env):
#   TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_FROM_NUMBER,
#   PUBLIC_BASE_URL, LIVE_CALLS_ENABLED,
#   REMINDER_MINUTES_BEFORE, REMINDER_POLL_SECONDS, SCHEDULER_ENABLED.
# """

# from __future__ import annotations

# import logging
# import threading
# import time
# import xml.etree.ElementTree as ET
# from datetime import datetime, timedelta
# from typing import Any

# import httpx

# from config import settings
# import db

# logger = logging.getLogger(__name__)

# # ── Shared URL / number helpers ───────────────────────────────────────────────

# def public_audio_url(filename: str) -> str:
#     """Public HTTPS URL for an MP3 served by telephony.py's /audio mount."""
#     base = (settings.public_base_url or "").rstrip("/")
#     return f"{base}/audio/{filename}"


# def public_webhook_url(path: str) -> str:
#     """Full public HTTPS URL for a webhook path."""
#     base = (settings.public_base_url or "").rstrip("/")
#     path = path if path.startswith("/") else f"/{path}"
#     return f"{base}{path}"


# def sanitize_e164(number: str) -> str:
#     """'+65-6951 5390' / '916290923609' → '+6569515390' / '+916290923609'."""
#     digits = "".join(c for c in (number or "") if c.isdigit())
#     return f"+{digits}" if digits else ""


# # ── Bengali spoken formatting (mirrors lis_service) ─────────────────────────

# _BN_SLOT_MAP = {
#     "08:00 AM": "সকাল আটটা",   "08:30 AM": "সকাল সাড়ে আটটা",
#     "09:00 AM": "সকাল নটা",    "09:30 AM": "সকাল সাড়ে নটা",
#     "10:00 AM": "সকাল দশটা",   "10:30 AM": "সকাল সাড়ে দশটা",
#     "11:00 AM": "সকাল এগারোটা", "11:30 AM": "সকাল সাড়ে এগারোটা",
#     "12:00 PM": "দুপুর বারোটা",
#     "02:00 PM": "দুপুর দুটো",   "02:30 PM": "দুপুর আড়াইটা",
#     "03:00 PM": "বিকেল তিনটা", "03:30 PM": "বিকেল সাড়ে তিনটা",
#     "04:00 PM": "বিকেল চারটা", "04:30 PM": "বিকেল সাড়ে চারটা",
#     "05:00 PM": "বিকেল পাঁচটা", "05:30 PM": "বিকেল সাড়ে পাঁচটা",
#     "06:00 PM": "সন্ধ্যা ছয়টা",
# }

# _BN_MONTHS = {1: "জানুয়ারি", 2: "ফেব্রুয়ারি", 3: "মার্চ", 4: "এপ্রিল",
#               5: "মে", 6: "জুন", 7: "জুলাই", 8: "আগস্ট",
#               9: "সেপ্টেম্বর", 10: "অক্টোবর", 11: "নভেম্বর", 12: "ডিসেম্বর"}

# _BN_DAYS = {"Monday": "সোমবার", "Tuesday": "মঙ্গলবার", "Wednesday": "বুধবার",
#             "Thursday": "বৃহস্পতিবার", "Friday": "শুক্রবার",
#             "Saturday": "শনিবার", "Sunday": "রবিবার"}


# _BN_HOUR_WORDS = {1: "একটা", 2: "দুটো", 3: "তিনটা", 4: "চারটা", 5: "পাঁচটা",
#                   6: "ছয়টা", 7: "সাতটা", 8: "আটটা", 9: "নটা", 10: "দশটা",
#                   11: "এগারোটা", 12: "বারোটা"}


# def slot_to_bn(slot: str) -> str:
#     """Mapped doctor slot → fixed phrase; any other HH:MM → natural fallback."""
#     if slot in _BN_SLOT_MAP:
#         return _BN_SLOT_MAP[slot]
#     try:
#         t = datetime.strptime(slot.strip(), "%I:%M %p")
#     except ValueError:
#         return slot
#     h, m = t.hour % 12 or 12, t.minute
#     if 5 <= t.hour < 12:
#         period = "সকাল"
#     elif 12 <= t.hour < 16:
#         period = "দুপুর"
#     elif 16 <= t.hour < 19:
#         period = "বিকেল"
#     else:
#         period = "রাত"
#     hour = _BN_HOUR_WORDS.get(h, str(h))
#     if m == 0:
#         return f"{period} {hour}"
#     if m == 30:
#         return f"{period} সাড়ে {hour}"
#     if m == 15:
#         return f"{period} {hour} পনেরো মিনিট"
#     return f"{period} {hour} {m} মিনিট"


# def date_to_bn(date_str: str) -> str:
#     try:
#         d = datetime.strptime(date_str, "%Y-%m-%d")
#         return f"{_BN_DAYS.get(d.strftime('%A'), d.strftime('%A'))}, {d.day} {_BN_MONTHS[d.month]}"
#     except ValueError:
#         return date_str


# def parse_appointment_start(appointment_date: str, slot: str) -> datetime | None:
#     """'2026-12-21' + '10:30 AM' → datetime(2026, 12, 21, 10, 30)."""
#     try:
#         return datetime.strptime(f"{appointment_date} {slot}", "%Y-%m-%d %I:%M %p")
#     except ValueError:
#         return None


# # ── TwiML builders ────────────────────────────────────────────────────────────

# def _xml(root: ET.Element) -> str:
#     return '<?xml version="1.0" encoding="UTF-8"?>' + ET.tostring(root, encoding="unicode")


# def build_gather_response(audio_url: str, gather_url: str) -> str:
#     """
#     TwiML for one conversation turn: play the assistant's audio as the
#     prompt of a speech-enabled <Gather>.

#     Why <Gather> and not <Play> + <Record>:
#       * <Record> accepts only trim="trim-silence" / "do-not-trim"; the old
#         trim="trim" produced invalid TwiML, so Twilio tore the call down
#         right after the greeting and the action webhook never fired.
#       * A prompt nested inside <Gather> can be interrupted by the caller
#         (speech or keypad) at any time, which gives real barge-in — a
#         top-level <Play> can never be interrupted.
#       * With input="speech" Twilio transcribes the utterance itself and
#         POSTs SpeechResult/Confidence to the action URL; speechTimeout
#         "auto" ends the gather at the caller's first speech pause, and
#         actionOnEmptyResult="true" still hits the webhook on silence so
#         the server can reprompt instead of dropping the call.
#     """
#     response = ET.Element("Response")
#     gather = ET.SubElement(response, "Gather")
#     gather.set("input", "speech dtmf")
#     gather.set("action", gather_url)
#     gather.set("method", "POST")
#     gather.set("language", settings.twilio_speech_language)
#     gather.set("speechTimeout", "auto")
#     gather.set("timeout", "4")
#     gather.set("actionOnEmptyResult", "true")
#     if audio_url:
#         play = ET.SubElement(gather, "Play")
#         play.text = audio_url
#     return _xml(response)


# def build_hangup_response(audio_url: str | None) -> str:
#     """TwiML: optionally play a closing message, then hang up."""
#     response = ET.Element("Response")
#     if audio_url:
#         play = ET.SubElement(response, "Play")
#         play.text = audio_url
#     ET.SubElement(response, "Hangup")
#     return _xml(response)


# # ── Twilio REST client ────────────────────────────────────────────────────────

# class TwilioClient:
#     """Thin Twilio Programmable Voice client using plain HTTP (no SDK dep)."""

#     API = "https://api.twilio.com/2010-04-01/Accounts"

#     def __init__(self):
#         self.sid = settings.twilio_account_sid
#         self.token = settings.twilio_auth_token
#         self.from_number = sanitize_e164(settings.twilio_from_number)
#         self._http = httpx.Client(auth=(self.sid, self.token), timeout=30.0)

#     @property
#     def configured(self) -> bool:
#         return bool(self.sid and self.token and self.from_number)

#     # ── outbound call ────────────────────────────────────────────────────────

#     def make_call(
#         self,
#         to: str,
#         flow_url: str,
#         status_callback_url: str | None = None,
#         time_limit: int = 300,
#         timeout_rings: int = 40,
#     ) -> dict[str, Any]:
#         to = sanitize_e164(to)
#         if not self.configured:
#             raise RuntimeError(
#                 "Twilio is not configured. Set TWILIO_ACCOUNT_SID, "
#                 "TWILIO_AUTH_TOKEN and TWILIO_FROM_NUMBER in .env."
#             )
#         if not settings.live_calls_enabled:
#             logger.warning("LIVE_CALLS_ENABLED=false — call to %s suppressed", to)
#             return {"suppressed": True, "to": to}

#         # Trial accounts reject optional params (Twilio "code 0": trial
#         # accounts have limited parameter access). Dial with the minimal
#         # trial-safe payload by default; add StatusCallback/TimeLimit/Timeout
#         # only when TWILIO_OPTIONAL_PARAMS=true on an upgraded account.
#         payload = {
#             "From": self.from_number,
#             "To": to,
#             "Url": flow_url,
#         }
#         if settings.twilio_optional_params:
#             payload["Timeout"] = str(timeout_rings)
#             payload["TimeLimit"] = str(time_limit)
#             if status_callback_url:
#                 payload["StatusCallback"] = status_callback_url
#                 payload["StatusCallbackMethod"] = "POST"

#         resp = self._http.post(f"{self.API}/{self.sid}/Calls.json", data=payload)
#         if resp.status_code >= 400:
#             body = resp.text.strip()
#             logger.error("Twilio call refused (HTTP %s): %s", resp.status_code, body)
#             raise RuntimeError(f"Twilio HTTP {resp.status_code}: {body}")
#         data = resp.json()
#         logger.info("Twilio call placed SID=%s → %s", data.get("sid", "?"), to)
#         return data

#     # ── recordings ──────────────────────────────────────────────────────────

#     def download_recording(self, recording_url: str) -> bytes:
#         """Fetch patient-speech recording bytes (Twilio posts this URL)."""
#         url = recording_url
#         if not url.endswith((".wav", ".mp3")):
#             url = f"{url}.wav"   # Twilio RecordingUrl lacks extension
#         resp = self._http.get(url)
#         resp.raise_for_status()
#         return resp.content

#     def get_call(self, call_sid: str) -> dict[str, Any]:
#         resp = self._http.get(f"{self.API}/{self.sid}/Calls/{call_sid}.json")
#         resp.raise_for_status()
#         return resp.json()

#     def close(self) -> None:
#         self._http.close()


# _client: TwilioClient | None = None


# def get_client() -> TwilioClient:
#     global _client
#     if _client is None:
#         _client = TwilioClient()
#     return _client


# # ── Public service façade (names telephony.py depends on) ────────────────────

# def make_call(to: str, flow_url: str, status_callback_url: str | None = None) -> dict:
#     return get_client().make_call(to, flow_url, status_callback_url)


# def download_recording(recording_url: str) -> bytes:
#     return get_client().download_recording(recording_url)


# # ── Personalised outbound greeting ────────────────────────────────────────────

# def reminder_greeting_for(appt: dict) -> str:
#     """
#     Bengali greeting for a reminder call, mentioning the patient by name,
#     their doctor, and the booked date/time.  Falls back to a generic
#     greeting when the join rows are missing.
#     """
#     name = appt.get("patient_name_bn") or appt.get("patient_name") or "মহাশয়"
#     doctor = appt.get("doctor_name_bn") or ""
#     date_bn = date_to_bn(appt.get("appointment_date", ""))
#     slot_bn = slot_to_bn(appt.get("slot", ""))
#     when = f"{date_bn}, {slot_bn}"

#     parts = [
#         f"নমস্কার {name}। আমি থিঙ্কল্যাব ডায়াগনস্টিক ল্যাবরেটরির এআই সহকারী থিঙ্কি বলছি।"
#     ]
#     if doctor:
#         parts.append(
#             f"মনে করিয়ে দিচ্ছি — আপনার {doctor}-এর অ্যাপয়েন্টমেন্ট {when}-এ রয়েছে, "
#             f"ঠিক এক ঘণ্টা পরে।"
#         )
#     else:
#         parts.append(f"মনে করিয়ে দিচ্ছি — আপনার অ্যাপয়েন্টমেন্ট {when}-এ রয়েছে, ঠিক এক ঘণ্টা পরে।")
#     parts.append("সময়মতো চলে আসবেন। আর কিছু জানতে চাইলে এখনই বলুন।")
#     return " ".join(parts)


# # ── Reminder engine (timestamp-precise) ──────────────────────────────────────

# class ReminderEngine:
#     """
#     Polls confirmed appointments and calls each patient exactly
#     REMINDER_MINUTES_BEFORE minutes ahead of that booking's own start
#     timestamp (appointment_date + slot), never twice.
#     """

#     def __init__(self):
#         self._already_called: set[str] = set()      # appointment ids handled this run
#         self._lock = threading.Lock()
#         self._stop = threading.Event()

#     # ── core scan ───────────────────────────────────────────────────────────

#     def due_appointments(self, now: datetime | None = None) -> list[dict]:
#         """
#         Confirmed, reminder-pending appointments whose start instant lies in
#         the ~1-hour-ahead window:  [now+45min, now+75min].
#         (Poll runs every minute, so a 30-minute tolerance guarantees each
#         booking is caught exactly once even if a poll is missed.)
#         """
#         now = now or datetime.now()
#         window_start = now + timedelta(minutes=settings.reminder_minutes_before - 15)
#         window_end = now + timedelta(minutes=settings.reminder_minutes_before + 15)

#         due: list[dict] = []
#         for appt in db.get_appointments_around_now(
#             days_back=0, days_forward=1
#         ):
#             start = parse_appointment_start(
#                 appt.get("appointment_date", ""), appt.get("slot", "")
#             )
#             if start is None:
#                 continue
#             if window_start <= start <= window_end:
#                 due.append(appt)
#         return due

#     # ── one scan pass ───────────────────────────────────────────────────────

#     def scan_once(self) -> int:
#         now = datetime.now()
#         placed = 0
#         for appt in self.due_appointments(now):
#             appt_id = appt.get("id", "")
#             with self._lock:
#                 if appt_id in self._already_called:
#                     continue
#                 self._already_called.add(appt_id)

#             phone = appt.get("patient_phone", "")
#             if not phone:
#                 logger.warning("Appointment %s has no patient phone — skipped", appt_id)
#                 continue

#             logger.info(
#                 "Reminder due: appointment %s → %s (%s %s)",
#                 appt_id, phone, appt.get("appointment_date"), appt.get("slot"),
#             )
#             try:
#                 call_patient(
#                     phone=phone,
#                     greeting=reminder_greeting_for(appt),
#                     purpose="appointment_reminder",
#                     appointment_id=appt_id,
#                 )
#                 db.mark_reminder_sent(appt_id)
#                 placed += 1
#             except Exception as exc:
#                 logger.error("Reminder call failed for %s: %s", appt_id, exc)
#                 with self._lock:
#                     self._already_called.discard(appt_id)   # retry next poll
#         return placed

#     # ── background loop ─────────────────────────────────────────────────────

#     def run_forever(self) -> None:
#         poll = max(10, settings.reminder_poll_seconds)
#         logger.info(
#             "Reminder engine started — polling every %ss for bookings starting "
#             "in ~%s minutes", poll, settings.reminder_minutes_before,
#         )
#         while not self._stop.is_set():
#             try:
#                 placed = self.scan_once()
#                 if placed:
#                     logger.info("Reminder engine placed %d call(s)", placed)
#             except Exception as exc:
#                 logger.error("Reminder scan error: %s", exc)
#             self._stop.wait(poll)

#     def stop(self) -> None:
#         self._stop.set()


# _engine: ReminderEngine | None = None
# _loop_thread: threading.Thread | None = None


# def start_reminder_loop() -> None:
#     """Start the timestamp-precise reminder background thread (idempotent)."""
#     global _engine, _loop_thread
#     if _loop_thread is not None and _loop_thread.is_alive():
#         return
#     if not get_client().configured:
#         logger.warning(
#             "Twilio not configured — reminder loop not started. "
#             "Set TWILIO_ACCOUNT_SID / TWILIO_AUTH_TOKEN / TWILIO_FROM_NUMBER."
#         )
#         return
#     if not settings.scheduler_enabled:
#         logger.info("SCHEDULER_ENABLED=false — reminder loop disabled")
#         return
#     _engine = ReminderEngine()
#     _loop_thread = threading.Thread(
#         target=_engine.run_forever, daemon=True, name="reminder-engine"
#     )
#     _loop_thread.start()


# def stop_reminder_loop() -> None:
#     if _engine is not None:
#         _engine.stop()


# def scan_reminders_once_for_test() -> int:
#     """Test hook: run a single scan pass synchronously."""
#     return ReminderEngine().scan_once()


# # ── Manual / immediate outbound call ─────────────────────────────────────────

# def call_patient(
#     phone: str,
#     greeting: str | None = None,
#     purpose: str = "manual",
#     appointment_id: str | None = None,
# ) -> dict:
#     """
#     Place an outbound Twilio call to `phone`.
#     When answered, telephony.py's outbound webhook plays `greeting`
#     (or a personalised default) and the full agent conversation begins.
#     """
#     flow_url = public_webhook_url("/webhook/call/outbound-flow")
#     status_url = public_webhook_url("/webhook/call/status")

#     # Stash per-call context so the outbound webhook can personalise
#     # the greeting for this exact phone without a DB write.
#     pending_outbound[phone] = {
#         "greeting": greeting,
#         "purpose": purpose,
#         "appointment_id": appointment_id,
#         "created_at": time.time(),
#     }

#     return make_call(to=phone, flow_url=flow_url, status_callback_url=status_url)


# # Context for outbound calls picked up by telephony.py's outbound webhook.
# # Keyed by sanitized patient phone; entries expire after 10 minutes.
# pending_outbound: dict[str, dict[str, Any]] = {}


# def take_pending_greeting(phone: str) -> str | None:
#     """Fetch and drop the outbound greeting prepared for this phone, if any."""
#     key = sanitize_e164(phone)
#     ctx = pending_outbound.pop(key, None)
#     if ctx is None:
#         # tolerant fallback: match by last 10 digits
#         tail = key[-10:] if key else ""
#         for k in list(pending_outbound.keys()):
#             if k[-10:] == tail:
#                 ctx = pending_outbound.pop(k)
#                 break
#     if ctx and time.time() - ctx.get("created_at", 0) < 600:
#         return ctx.get("greeting")
#     return None
