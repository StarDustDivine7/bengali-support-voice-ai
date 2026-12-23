"""
session_manager.py — Per-call session state, history, action log, and lifecycle.

Each inbound or outbound call gets one CallSession.
SessionManager is a process-wide registry of active sessions.

CallSession tracks:
  - call_id, call_sid (provider), direction, patient phone/ID
  - full conversation history (user + assistant turns)
  - detected intents per turn
  - action log (structured actions executed during the call)
  - escalation flag + reason
  - call start time, last activity time

SessionManager:
  - create(phone, direction, call_sid) → CallSession
  - get(call_id) → CallSession | None
  - close(call_id) → persists to DB and removes from active map
  - cleanup_idle() → closes sessions silent for > session_idle_timeout seconds
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import db
from config import settings

logger = logging.getLogger(__name__)

# ── CallSession ───────────────────────────────────────────────────────────────

@dataclass
class CallSession:
    call_id: str
    call_sid: str | None
    direction: str                    # 'inbound' | 'outbound'
    patient_phone: str | None
    patient_id: str | None = None
    patient_name_bn: str | None = None
    patient_address: str | None = None

    started_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)

    # Conversation history: list of {"role": "user"|"assistant", "content": str}
    _history: list[dict[str, str]] = field(default_factory=list)
    # Per-turn intents (parallel to _history)
    _intents: list[str] = field(default_factory=list)
    # Structured action log
    _actions: list[dict[str, Any]] = field(default_factory=list)

    # State flags
    is_closed: bool = False
    is_escalated: bool = False
    escalation_reason: str = ""
    last_intent: str = "unknown"

    # Turn counter
    turn_index: int = 0

    # ── History ───────────────────────────────────────────────────────────────

    def add_turn(
        self,
        role: str,         # 'user' | 'assistant'
        text: str,
        intent: str = "",
        language: str = "bn",
    ) -> None:
        self._history.append({"role": role, "content": text})
        self._intents.append(intent)

        # Persist to DB
        db.save_turn(
            call_id=self.call_id,
            turn_index=self.turn_index,
            role=role,
            text=text,
            intent=intent,
            language=language,
        )
        self.turn_index += 1
        self.last_active = time.time()

    def get_history_for_llm(
        self, max_turns: int | None = None
    ) -> list[dict[str, str]]:
        """
        Return conversation history formatted for LLM consumption.
        Keeps the last `max_turns` user+assistant pairs.
        """
        limit = (max_turns or settings.max_history_turns) * 2
        return self._history[-limit:]

    def get_full_transcript(self) -> list[dict]:
        """Return the full history with intent annotations."""
        result = []
        for i, turn in enumerate(self._history):
            result.append({
                **turn,
                "intent": self._intents[i] if i < len(self._intents) else "",
                "turn_index": i,
            })
        return result

    # ── Action log ────────────────────────────────────────────────────────────

    def log_action(
        self,
        action_type: str,
        payload: dict | None = None,
        success: bool = True,
        error: str = "",
    ) -> None:
        entry = {
            "action_type": action_type,
            "payload": payload or {},
            "success": success,
            "error": error,
            "timestamp": datetime.utcnow().isoformat(),
        }
        self._actions.append(entry)
        db.log_action(
            call_id=self.call_id,
            action_type=action_type,
            payload=payload,
            success=success,
            error_message=error,
        )
        logger.info(
            "[%s] action_logged type=%s success=%s",
            self.call_id, action_type, success,
        )

    def get_action_log(self) -> list[dict]:
        return list(self._actions)

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def escalate(self, reason: str = "") -> None:
        self.is_escalated = True
        self.escalation_reason = reason
        self.log_action("escalate", {"reason": reason})
        logger.warning("[%s] ESCALATED reason=%s", self.call_id, reason)

    def close(self) -> None:
        """Mark session as closed. SessionManager.close() calls this + persists."""
        self.is_closed = True

    @property
    def duration_secs(self) -> int:
        return int(time.time() - self.started_at)

    @property
    def is_idle(self) -> bool:
        return (time.time() - self.last_active) > settings.session_idle_timeout

    def __repr__(self) -> str:
        return (
            f"<CallSession call_id={self.call_id} "
            f"phone={self.patient_phone} turns={self.turn_index} "
            f"closed={self.is_closed}>"
        )


# ── SessionManager ────────────────────────────────────────────────────────────

class SessionManager:
    """
    Thread-safe registry of all active CallSessions.
    Maintains one session per call_id in memory;
    closed sessions are flushed to the database.
    """

    def __init__(self):
        self._sessions: dict[str, CallSession] = {}
        self._lock = threading.Lock()

    # ── Create ────────────────────────────────────────────────────────────────

    def create(
        self,
        patient_phone: str | None = None,
        direction: str = "inbound",
        call_sid: str | None = None,
    ) -> CallSession:
        call_id = f"CALL-{uuid.uuid4().hex[:12].upper()}"

        # Persist call log row immediately
        db.create_call_log(
            {
                "id": call_id,
                "call_sid": call_sid,
                "direction": direction,
                "patient_phone": patient_phone,
            }
        )

        session = CallSession(
            call_id=call_id,
            call_sid=call_sid,
            direction=direction,
            patient_phone=patient_phone,
        )

        with self._lock:
            self._sessions[call_id] = session

        logger.info(
            "Session created call_id=%s phone=%s direction=%s",
            call_id, patient_phone, direction,
        )
        return session

    # ── Get ───────────────────────────────────────────────────────────────────

    def get(self, call_id: str) -> CallSession | None:
        with self._lock:
            return self._sessions.get(call_id)

    def get_by_sid(self, call_sid: str) -> CallSession | None:
        with self._lock:
            for s in self._sessions.values():
                if s.call_sid == call_sid:
                    return s
        return None

    def all_active(self) -> list[CallSession]:
        with self._lock:
            return [s for s in self._sessions.values() if not s.is_closed]

    # ── Attach patient ────────────────────────────────────────────────────────

    def attach_patient(
        self,
        call_id: str,
        patient_id: str,
        name_bn: str = "",
        address: str = "",
    ) -> None:
        session = self.get(call_id)
        if not session:
            return
        session.patient_id = patient_id
        session.patient_name_bn = name_bn
        session.patient_address = address
        # Update DB row
        with db.get_db() as conn:
            conn.execute(
                "UPDATE call_logs SET patient_id = ? WHERE id = ?",
                (patient_id, call_id),
            )
        logger.info("[%s] patient attached id=%s", call_id, patient_id)

    # ── Close ─────────────────────────────────────────────────────────────────

    def close(
        self,
        call_id: str,
        summary: str = "",
        engine=None,          # ConversationEngine, optional
    ) -> None:
        """
        Close a session:
          1. Generate call summary (via engine if provided).
          2. Persist final state to call_logs.
          3. Remove from active map.
        """
        session = self.get(call_id)
        if not session:
            return

        session.close()

        # Generate summary
        if not summary and engine:
            try:
                summary = engine.generate_call_summary(session)
            except Exception as exc:
                logger.warning("Summary generation failed: %s", exc)
                summary = ""

        status = "escalated" if session.is_escalated else "completed"

        db.close_call_log(
            call_id=call_id,
            status=status,
            summary=summary,
            escalated=session.is_escalated,
            escalation_reason=session.escalation_reason,
            duration_secs=session.duration_secs,
        )

        with self._lock:
            self._sessions.pop(call_id, None)

        logger.info(
            "Session closed call_id=%s status=%s duration=%ds turns=%d",
            call_id, status, session.duration_secs, session.turn_index,
        )

    # ── Idle cleanup ──────────────────────────────────────────────────────────

    def cleanup_idle(self, engine=None) -> int:
        """
        Close sessions that have been idle beyond session_idle_timeout.
        Returns the number of sessions closed.
        """
        idle_ids: list[str] = []
        with self._lock:
            for call_id, session in self._sessions.items():
                if not session.is_closed and session.is_idle:
                    idle_ids.append(call_id)

        for call_id in idle_ids:
            logger.info("Closing idle session %s", call_id)
            self.close(call_id, summary="Session closed due to inactivity.", engine=engine)

        return len(idle_ids)

    # ── Stats ─────────────────────────────────────────────────────────────────

    def stats(self) -> dict:
        with self._lock:
            active = [s for s in self._sessions.values() if not s.is_closed]
        return {
            "active_sessions": len(active),
            "sessions": [
                {
                    "call_id": s.call_id,
                    "phone": s.patient_phone,
                    "direction": s.direction,
                    "turns": s.turn_index,
                    "duration_secs": s.duration_secs,
                    "is_escalated": s.is_escalated,
                }
                for s in active
            ],
        }


# ── Module-level singleton ────────────────────────────────────────────────────

session_manager = SessionManager()
