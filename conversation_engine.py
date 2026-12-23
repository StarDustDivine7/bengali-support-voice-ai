"""
conversation_engine.py — Gemini 2.0 Flash Bengali conversation engine.

Architecture
────────────
  ConversationEngine.reply(session, user_text)
    │
    ├─ 1. Classify intent  (intent_classifier.py)
    ├─ 2. Retrieve RAG context  (rag_implement.PolicyRAG)
    ├─ 3. Build LIS function results for Gemini  (lis_service.LISService)
    ├─ 4. Build system prompt + history → Gemini 2.0 Flash
    ├─ 5. Parse Gemini response for structured actions
    ├─ 6. Execute actions via LISService, persist via db.py
    └─ 7. Return final Bengali text reply

Gemini is given the full conversation history every turn (up to
settings.max_history_turns), so it maintains context naturally.

LIS data is injected into the system prompt as structured context blocks
(patient info, upcoming appointments, pending reports) so Gemini never
hallucinates patient-specific facts.

Action parsing: Gemini may embed action directives inside its response
using the format  [[ACTION: <json>]]  which are stripped before TTS
and executed by the engine before returning the reply.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import TYPE_CHECKING, Any

from config import settings
from intent_classifier import classify, IntentLabel
from lis_service import LISService

if TYPE_CHECKING:
    from session_manager import CallSession

logger = logging.getLogger(__name__)

# ── Lazy LLM clients ─────────────────────────────────────────────────────────

_gemini_client = None
_groq_client = None


def _get_gemini():
    global _gemini_client
    if _gemini_client is None:
        try:
            from google import genai
            _gemini_client = genai.Client(api_key=settings.gemini_api_key)
            logger.info("Gemini client initialised (%s)", settings.gemini_model)
        except Exception as exc:
            logger.error("Gemini init failed: %s", exc)
            raise
    return _gemini_client


def _get_groq():
    global _groq_client
    if _groq_client is None:
        try:
            from groq import Groq
            _groq_client = Groq(api_key=settings.groq_api_key)
            logger.info("Groq client initialised (%s)", settings.groq_model)
        except Exception as exc:
            logger.error("Groq init failed: %s", exc)
            raise
    return _groq_client


# ── System prompt ─────────────────────────────────────────────────────────────

_SYSTEM_PROMPT_TEMPLATE = """\
তুমি থিঙ্কল্যাব ডায়াগনস্টিক ল্যাবরেটরির একজন বাংলা-ভাষী AI রিসেপশনিস্ট।
তোমার নাম "থিঙ্কি"।

## তোমার কাজ
- রোগীর সাথে সম্পূর্ণ বাংলায় কথা বলো।
- অ্যাপয়েন্টমেন্ট বুকিং, বাতিল, পরিবর্তন করো।
- ডাক্তার ও পরীক্ষার তথ্য দাও।
- রিপোর্টের অবস্থা জানাও।
- বাড়িতে নমুনা সংগ্রহ বুক করো।
- জরুরি পরিস্থিতিতে সঙ্গে সঙ্গে মানব কর্মীর কাছে এস্কেলেট করো।

## কথা বলার নিয়ম
- সংক্ষিপ্ত, স্বাভাবিক বাংলায় কথা বলো — যেন ফোনে কথা হচ্ছে।
- একবারে শুধু একটা প্রশ্ন করো।
- রোগীর নাম জানলে সম্বোধন করো।
- সংখ্যা বাংলায় বলো (৫০০ → পাঁচশো টাকা)।
- Markdown, তালিকা বা বুলেট ব্যবহার করো না — শুধু কথ্য বাক্য।
- প্রয়োজনীয় তথ্য না পেলে বিনয়ের সাথে জিজ্ঞেস করো।

## অ্যাকশন নির্দেশনা
যখন তুমি কোনো LIS অপারেশন করতে চাও, তোমার উত্তরের মধ্যে এই ফরম্যাটে লিখবে:
[[ACTION: {{"type": "book_appointment", "doctor_id": "DOC001", "date": "2025-01-15", "slot": "10:00 AM"}}]]
[[ACTION: {{"type": "cancel_appointment", "appointment_id": "APT123"}}]]
[[ACTION: {{"type": "reschedule_appointment", "appointment_id": "APT123", "new_date": "2025-01-16", "new_slot": "11:00 AM"}}]]
[[ACTION: {{"type": "book_home_collection", "test_ids": ["TST001"], "date": "2025-01-15", "slot": "08:00 AM", "address": "রোগীর ঠিকানা"}}]]
[[ACTION: {{"type": "escalate", "reason": "emergency"}}]]

## রোগীর তথ্য
{patient_context}

## আজকের তারিখ ও সময়
{current_datetime}

## উপলব্ধ বিভাগ
{departments}

## প্রাসঙ্গিক তথ্য (জ্ঞানভাণ্ডার থেকে)
{rag_context}
"""

# ── Action parser ─────────────────────────────────────────────────────────────

_ACTION_PATTERN = re.compile(r"\[\[ACTION:\s*(\{.*?\})\]\]", re.DOTALL)


def _extract_actions(text: str) -> tuple[str, list[dict]]:
    """Strip [[ACTION:...]] blocks from text and return (clean_text, actions)."""
    actions: list[dict] = []
    for match in _ACTION_PATTERN.finditer(text):
        try:
            actions.append(json.loads(match.group(1)))
        except json.JSONDecodeError:
            logger.warning("Malformed action JSON: %s", match.group(1))
    clean = _ACTION_PATTERN.sub("", text).strip()
    # Collapse extra whitespace left by removals
    clean = re.sub(r"\s{2,}", " ", clean)
    return clean, actions


# ── Action executor ───────────────────────────────────────────────────────────

class ActionExecutor:
    def __init__(self, lis: LISService):
        self.lis = lis

    def execute(
        self, action: dict, session: "CallSession"
    ) -> tuple[str, bool]:
        """
        Execute a single action.
        Returns (result_message_bn, success).
        """
        atype = action.get("type", "")

        if atype == "book_appointment":
            return self._book_appointment(action, session)
        if atype == "cancel_appointment":
            return self._cancel_appointment(action, session)
        if atype == "reschedule_appointment":
            return self._reschedule_appointment(action, session)
        if atype == "book_home_collection":
            return self._book_home_collection(action, session)
        if atype == "escalate":
            session.escalate(action.get("reason", "patient_request"))
            return "", True
        logger.warning("Unknown action type: %s", atype)
        return "", False

    def _book_appointment(
        self, action: dict, session: "CallSession"
    ) -> tuple[str, bool]:
        pid = session.patient_id
        if not pid:
            return "দুঃখিত, রোগীর তথ্য যাচাই করা যায়নি।", False
        ok, appt, msg = self.lis.book_appointment(
            patient_id=pid,
            doctor_id=action.get("doctor_id", ""),
            appointment_date=action.get("date", ""),
            slot=action.get("slot", ""),
            reason=action.get("reason", ""),
            call_id=session.call_id,
        )
        if ok and appt:
            session.log_action("book_appointment", appt, success=True)
        return msg, ok

    def _cancel_appointment(
        self, action: dict, session: "CallSession"
    ) -> tuple[str, bool]:
        pid = session.patient_id
        if not pid:
            return "দুঃখিত, রোগীর তথ্য যাচাই করা যায়নি।", False
        ok, msg = self.lis.cancel_appointment(
            appointment_id=action.get("appointment_id", ""),
            patient_id=pid,
            reason=action.get("reason", "patient_request"),
        )
        session.log_action(
            "cancel_appointment",
            {"appointment_id": action.get("appointment_id")},
            success=ok,
        )
        return msg, ok

    def _reschedule_appointment(
        self, action: dict, session: "CallSession"
    ) -> tuple[str, bool]:
        pid = session.patient_id
        if not pid:
            return "দুঃখিত, রোগীর তথ্য যাচাই করা যায়নি।", False
        ok, appt, msg = self.lis.reschedule_appointment(
            appointment_id=action.get("appointment_id", ""),
            patient_id=pid,
            new_date=action.get("new_date", ""),
            new_slot=action.get("new_slot", ""),
        )
        session.log_action(
            "reschedule_appointment",
            {"appointment_id": action.get("appointment_id")},
            success=ok,
        )
        return msg, ok

    def _book_home_collection(
        self, action: dict, session: "CallSession"
    ) -> tuple[str, bool]:
        pid = session.patient_id
        if not pid:
            return "দুঃখিত, রোগীর তথ্য যাচাই করা যায়নি।", False
        ok, hc, msg = self.lis.book_home_collection(
            patient_id=pid,
            test_ids=action.get("test_ids", []),
            collection_date=action.get("date", ""),
            collection_slot=action.get("slot", ""),
            address=action.get("address", session.patient_address or ""),
            call_id=session.call_id,
        )
        if ok and hc:
            session.log_action("book_home_collection", hc, success=True)
        return msg, ok


# ── Main engine ───────────────────────────────────────────────────────────────

class ConversationEngine:
    """
    Drives a single call conversation.
    One instance is shared across all calls (stateless except for clients).
    Session state is carried by CallSession.
    """

    def __init__(self, rag=None):
        self.lis = LISService()
        self.executor = ActionExecutor(self.lis)
        self.rag = rag  # PolicyRAG instance, injected from main.py

    # ── Cold-start warmup ─────────────────────────────────────────────────────

    def warmup(self) -> None:
        """
        Pre-create the LLM clients so the first live call turn does not pay
        the client-initialisation cost inside Twilio's ~10s gather-response
        budget. Safe to call repeatedly; failures stay non-fatal.
        """
        if settings.gemini_api_key:
            try:
                _get_gemini()
            except Exception as exc:
                logger.warning("Gemini warmup failed: %s", exc)
        if settings.groq_api_key:
            try:
                _get_groq()
            except Exception as exc:
                logger.warning("Groq warmup failed: %s", exc)

    # ── Public entry point ────────────────────────────────────────────────────

    def reply(
        self,
        session: "CallSession",
        user_text: str,
    ) -> str:
        """
        Process one user turn and return a Bengali text reply.
        Side-effects: updates session history, executes LIS actions, persists turns.
        """
        t0 = time.time()

        # 1. Classify intent
        intent = classify(user_text)
        session.last_intent = intent
        logger.info("[%s] intent=%s text='%s'", session.call_id, intent, user_text[:80])

        # 2. Emergency — short-circuit
        if intent == "emergency" or self.lis.should_escalate(user_text):
            session.escalate("emergency_keywords")
            reply_text = (
                "আপনার কথা শুনে মনে হচ্ছে এটি একটি জরুরি পরিস্থিতি। "
                "অনুগ্রহ করে এখনই নিকটতম হাসপাতালের জরুরি বিভাগে যান। "
                "আমি এখন আমাদের সিনিয়র কর্মীকে জানাচ্ছি।"
            )
            session.add_turn("user", user_text, intent)
            session.add_turn("assistant", reply_text, "emergency")
            return reply_text

        # 3. Farewell
        if intent == "farewell":
            reply_text = (
                "ঠিক আছে। থিঙ্কল্যাবে ফোন করার জন্য ধন্যবাদ। "
                "সুস্থ থাকবেন, ভালো থাকবেন।"
            )
            session.add_turn("user", user_text, intent)
            session.add_turn("assistant", reply_text, "farewell")
            session.close()
            return reply_text

        # 4. RAG retrieval
        rag_context = ""
        if self.rag:
            try:
                rag_context = self.rag.search(user_text) or ""
            except Exception as exc:
                logger.warning("RAG search failed: %s", exc)

        # 5. Build patient context block
        patient_ctx_str = "রোগীর তথ্য পাওয়া যায়নি।"
        if session.patient_id:
            ctx = self.lis.build_patient_context(session.patient_id)
            if ctx:
                patient_ctx_str = json.dumps(ctx, ensure_ascii=False, indent=2)

        # 6. Build departments list
        try:
            departments = "、".join(self.lis.get_all_departments())
        except Exception:
            departments = "হার্ট বিভাগ, চর্মরোগ বিভাগ, সাধারণ চিকিৎসা বিভাগ"

        # 7. Build system prompt
        from datetime import datetime
        system_prompt = _SYSTEM_PROMPT_TEMPLATE.format(
            patient_context=patient_ctx_str,
            current_datetime=datetime.now().strftime("%A, %d %B %Y, %I:%M %p"),
            departments=departments,
            rag_context=rag_context or "প্রাসঙ্গিক তথ্য পাওয়া যায়নি।",
        )

        # 8. Build conversation history for Gemini
        history = session.get_history_for_llm()

        # 9. Call LLM
        raw_reply = self._call_llm(system_prompt, history, user_text)

        # 10. Parse and execute actions
        clean_reply, actions = _extract_actions(raw_reply)
        action_messages: list[str] = []

        for action in actions:
            action_msg, success = self.executor.execute(action, session)
            if action_msg:
                action_messages.append(action_msg)
            logger.info(
                "[%s] action=%s success=%s", session.call_id, action.get("type"), success
            )

        # If action produced a definitive message (booking confirm etc.), append it
        if action_messages:
            clean_reply = (clean_reply + " " + " ".join(action_messages)).strip()

        # 11. Persist turns
        session.add_turn("user", user_text, intent)
        session.add_turn("assistant", clean_reply, intent)

        logger.info(
            "[%s] reply generated in %.2fs", session.call_id, time.time() - t0
        )
        return clean_reply

    # ── LLM call with Groq fallback ───────────────────────────────────────────

    def _call_llm(
        self,
        system_prompt: str,
        history: list[dict],
        user_text: str,
    ) -> str:
        """Call Gemini 2.0 Flash; fall back to Groq if Gemini fails."""
        if settings.gemini_api_key:
            try:
                return self._call_gemini(system_prompt, history, user_text)
            except Exception as exc:
                logger.warning("Gemini failed (%s), trying Groq …", exc)

        if settings.groq_api_key:
            try:
                return self._call_groq(system_prompt, history, user_text)
            except Exception as exc:
                logger.error("Groq also failed: %s", exc)

        return self._static_fallback(user_text)

    def _call_gemini(
        self,
        system_prompt: str,
        history: list[dict],
        user_text: str,
    ) -> str:
        from google import genai as google_genai
        from google.genai import types as genai_types

        client = _get_gemini()

        # Build contents list from history (alternating user/model)
        contents = []
        for turn in history[-(settings.max_history_turns * 2):]:
            role = "user" if turn["role"] == "user" else "model"
            contents.append(
                genai_types.Content(
                    role=role,
                    parts=[genai_types.Part(text=turn["content"])],
                )
            )

        # Add current user message
        # On the very first turn, embed system prompt in the user message
        # for models that don't support system_instruction natively
        if not contents:
            user_msg = f"{system_prompt}\n\nরোগী বলছেন: {user_text}"
        else:
            user_msg = user_text

        contents.append(
            genai_types.Content(
                role="user",
                parts=[genai_types.Part(text=user_msg)],
            )
        )

        response = client.models.generate_content(
            model=settings.gemini_model,
            contents=contents,
            config=genai_types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=settings.gemini_temperature,
                max_output_tokens=settings.gemini_max_output_tokens,
            ),
        )
        return response.text.strip()

    def _call_groq(
        self,
        system_prompt: str,
        history: list[dict],
        user_text: str,
    ) -> str:
        client = _get_groq()
        messages = [{"role": "system", "content": system_prompt}]
        for turn in history[-(settings.max_history_turns * 2):]:
            messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append({"role": "user", "content": user_text})

        response = client.chat.completions.create(
            model=settings.groq_model,
            messages=messages,
            max_tokens=settings.gemini_max_output_tokens,
            temperature=settings.gemini_temperature,
        )
        return response.choices[0].message.content.strip()

    @staticmethod
    def _static_fallback(user_text: str) -> str:
        """Last resort when all LLMs are unavailable."""
        logger.error("All LLMs unavailable — returning static fallback")
        return (
            "দুঃখিত, এই মুহূর্তে আমাদের সিস্টেমে কিছু সমস্যা হচ্ছে। "
            "একটু পরে আবার ফোন করুন অথবা সরাসরি ল্যাবে যোগাযোগ করুন।"
        )

    # ── Call summary generation ───────────────────────────────────────────────

    def generate_call_summary(self, session: "CallSession") -> str:
        """Generate a concise Bengali+English summary of the completed call."""
        history = session.get_history_for_llm()
        if not history:
            return "No conversation recorded."

        transcript = "\n".join(
            f"{'Patient' if t['role'] == 'user' else 'Assistant'}: {t['content']}"
            for t in history
        )
        actions = session.get_action_log()
        actions_str = json.dumps(actions, ensure_ascii=False) if actions else "none"

        prompt = (
            f"Summarise this medical receptionist call in 2–3 English sentences. "
            f"Include: patient intent, actions taken, outcome.\n\n"
            f"Transcript:\n{transcript[:3000]}\n\nActions: {actions_str}"
        )

        try:
            if settings.gemini_api_key:
                from google import genai as google_genai
                client = _get_gemini()
                resp = client.models.generate_content(
                    model=settings.gemini_model,
                    contents=prompt,
                )
                return resp.text.strip()
        except Exception as exc:
            logger.warning("Summary generation failed: %s", exc)

        return f"Call with {len(history)} turns. Actions: {actions_str[:200]}"
