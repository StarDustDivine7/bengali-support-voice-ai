"""
livekit_agent.py — LiveKit Agents worker for ThinkLab Bengali Voice AI.

Call path:
  Linphone (1002) -> Asterisk (:5060) -> LiveKit SIP (thinkkit-sip:5060)
  -> LiveKit Server (:7880) -> livekit_agent.py
     * Silero VAD (sub-second turn detection + real barge-in)
     * Deepgram Nova-3 streaming STT (language=bn)
     * Existing AI logic (ConversationEngine + PolicyRAG + LISService + db.py)
     * ElevenLabs Flash v2.5 streaming TTS (+ normalize_bengali_for_tts)

Usage:
  bash run_livekit_agent.sh           # production worker mode ("start")
  bash run_livekit_agent.sh dev       # dev mode with auto-reload
"""

from __future__ import annotations

import os

# Block HuggingFace hub traffic before importing transformers/sentence-transformers
# so local cached embeddings load instantly with zero network stalls.
for _var, _val in {
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "DISABLE_TELEMETRY": "1",
    "DO_NOT_TRACK": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "TOKENIZERS_PARALLELISM": "false",
}.items():
    os.environ.setdefault(_var, _val)

import asyncio
import json
import logging
import time
from typing import Any, AsyncIterable

from livekit import api as lkapi
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    ModelSettings,
    cli,
    llm,
)
from livekit.plugins import deepgram, elevenlabs, silero

from bengali_normalizer import normalize_bengali_for_tts
from config import settings
from conversation_engine import ConversationEngine
import db
from elevenlabs_tts import _model_accepts_language_code
from lis_service import LISService
from rag_implement import PolicyRAG
from session_manager import CallSession, session_manager

logger = logging.getLogger("thinklab.livekit")

_TURN_TIMEOUT_SECS = 15.0
_FALLBACK_REPLY_BN = (
    "দুঃখিত, একটু সমস্যা হচ্ছে। অনুগ্রহ করে আবার বলবেন?"
)


def _setup_logging() -> None:
    os.makedirs("logs", exist_ok=True)
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    root = logging.getLogger()
    root.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))
    if not any(isinstance(h, logging.FileHandler) for h in root.handlers):
        fh = logging.FileHandler("logs/livekit_agent.log", encoding="utf-8")
        fh.setFormatter(logging.Formatter(fmt))
        root.addHandler(fh)
    if not any(type(h) is logging.StreamHandler for h in root.handlers):
        sh = logging.StreamHandler()
        sh.setFormatter(logging.Formatter(fmt))
        root.addHandler(sh)


def _init_thinklab_components() -> dict[str, Any]:
    """Initialize DB, seed JSONs, RAG, LLM clients, LIS, and Silero VAD."""
    t0 = time.time()
    db.init_db()
    for path, seed_fn in [
        (settings.doctors_data_path, db.seed_doctors),
        (settings.tests_data_path, db.seed_lab_tests),
        (settings.patients_data_path, db.seed_patients),
    ]:
        try:
            with open(path, encoding="utf-8") as f:
                seed_fn(json.load(f))
        except Exception as exc:
            logger.warning("Seed %s failed: %s", path, exc)

    rag = PolicyRAG(
        kb_path=settings.knowledge_base_path,
        cache_path=settings.embedding_cache_path,
    )
    engine = ConversationEngine(rag=rag)
    engine.warmup()
    lis = LISService()
    vad = silero.VAD.load(
        min_speech_duration=0.08,
        min_silence_duration=0.6,
        prefix_padding_duration=0.4,
        activation_threshold=0.5,
    )
    logger.info("Prewarmed ThinkLab components in %.2fs", time.time() - t0)
    return {"rag": rag, "engine": engine, "lis": lis, "vad": vad}


def prewarm(proc: JobProcess) -> None:
    _setup_logging()
    proc.userdata["thinklab"] = _init_thinklab_components()


def _extract_caller_phone(participant: Any) -> str:
    """Resolve caller phone/extension from SIP participant metadata."""
    attrs = getattr(participant, "attributes", None) or {}
    phone = attrs.get("sip.phoneNumber") or attrs.get("sip.callFrom") or ""
    if not phone:
        ident = getattr(participant, "identity", "") or ""
        phone = ident.removeprefix("sip_")
    return phone.strip() or "unknown"


def _build_elevenlabs_tts() -> elevenlabs.TTS:
    voice_settings = elevenlabs.VoiceSettings(
        stability=settings.elevenlabs_stability,
        similarity_boost=settings.elevenlabs_similarity_boost,
        style=0.0,
        use_speaker_boost=True,
    )
    kwargs: dict[str, Any] = {
        "api_key": settings.elevenlabs_api_key,
        "voice_id": settings.elevenlabs_voice_id,
        "model": settings.elevenlabs_model_id,
        "voice_settings": voice_settings,
    }
    if _model_accepts_language_code(settings.elevenlabs_model_id):
        kwargs["language"] = "bn"
    return elevenlabs.TTS(**kwargs)


def _extract_latest_user_text(chat_ctx: llm.ChatContext) -> str:
    """Get the most recent user message text from LiveKit's ChatContext."""
    for msg in reversed(chat_ctx.messages()):
        if getattr(msg, "role", None) == "user":
            text = (getattr(msg, "text_content", None) or "").strip()
            if text:
                return text
    return ""


class ThinkLabAgent(Agent):
    """Bridges LiveKit AgentSession turns into ThinkLab's ConversationEngine."""

    def __init__(
        self,
        *,
        ctx: JobContext,
        engine: ConversationEngine,
        call_session: CallSession,
    ) -> None:
        super().__init__(
            instructions=(
                "You are Thinky, the Bengali diagnostic laboratory voice receptionist "
                "for ThinkLab."
            )
        )
        self._ctx = ctx
        self._engine = engine
        self._call_session = call_session
        self._hangup_scheduled = False

    async def llm_node(
        self,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool],
        model_settings: ModelSettings,
    ) -> AsyncIterable[str]:
        user_text = _extract_latest_user_text(chat_ctx)
        if not user_text:
            return

        t0 = time.time()
        logger.info("[%s] STT final: %r", self._call_session.call_id, user_text[:160])

        try:
            reply_raw = await asyncio.wait_for(
                asyncio.to_thread(self._engine.reply, self._call_session, user_text),
                timeout=_TURN_TIMEOUT_SECS,
            )
        except asyncio.TimeoutError:
            logger.error(
                "[%s] ConversationEngine timed out after %.1fs",
                self._call_session.call_id,
                _TURN_TIMEOUT_SECS,
            )
            reply_raw = _FALLBACK_REPLY_BN
        except Exception as exc:
            logger.exception("[%s] ConversationEngine failed: %s", self._call_session.call_id, exc)
            reply_raw = _FALLBACK_REPLY_BN

        reply_tts = normalize_bengali_for_tts(reply_raw) or _FALLBACK_REPLY_BN
        logger.info(
            "[%s] Engine reply in %.2fs (tts_len=%d, closed=%s, escalated=%s): %r",
            self._call_session.call_id,
            time.time() - t0,
            len(reply_tts),
            self._call_session.is_closed,
            self._call_session.is_escalated,
            reply_tts[:160],
        )

        if (self._call_session.is_closed or self._call_session.is_escalated) and not self._hangup_scheduled:
            self._hangup_scheduled = True
            asyncio.create_task(self._hangup_after_playout())

        yield reply_tts

    async def _hangup_after_playout(self) -> None:
        """Let the farewell/escalation TTS finish playing, then delete the room."""
        try:
            # Give AgentSession a moment to attach current_speech for this turn.
            await asyncio.sleep(0.25)
            speech = self.session.current_speech
            if speech is not None:
                await asyncio.wait_for(speech.wait_for_playout(), timeout=15.0)
            await asyncio.sleep(0.5)
        except Exception as exc:
            logger.debug("[%s] Playout wait ended early: %s", self._call_session.call_id, exc)

        try:
            await self._ctx.api.room.delete_room(
                lkapi.DeleteRoomRequest(room=self._ctx.room.name)
            )
            logger.info("[%s] Deleted room %s after closing call", self._call_session.call_id, self._ctx.room.name)
        except Exception as exc:
            logger.debug("[%s] Room already closed (%s)", self._call_session.call_id, exc)


server = AgentServer(
    ws_url=settings.livekit_url,
    api_key=settings.livekit_api_key,
    api_secret=settings.livekit_api_secret,
    initialize_process_timeout=60.0,
    num_idle_processes=1,
    setup_fnc=prewarm,
)


@server.rtc_session(agent_name=settings.livekit_agent_name)
async def entrypoint(ctx: JobContext) -> None:
    _setup_logging()

    if not settings.deepgram_api_key:
        raise RuntimeError("DEEPGRAM_API_KEY is not set in .env")
    if not settings.elevenlabs_api_key:
        raise RuntimeError("ELEVENLABS_API_KEY is not set in .env")

    components = ctx.proc.userdata.get("thinklab")
    if components is None:
        components = await asyncio.to_thread(_init_thinklab_components)
        ctx.proc.userdata["thinklab"] = components

    engine: ConversationEngine = components["engine"]
    lis: LISService = components["lis"]
    vad = components["vad"]

    await ctx.connect()
    participant = await ctx.wait_for_participant()
    caller = _extract_caller_phone(participant)

    call_session = await asyncio.to_thread(
        session_manager.create,
        patient_phone=caller,
        direction="inbound",
        call_sid=ctx.room.name,
    )
    closed_flag = False
    close_lock = asyncio.Lock()

    async def _close_session_once() -> None:
        nonlocal closed_flag
        async with close_lock:
            if closed_flag:
                return
            closed_flag = True
            await asyncio.to_thread(session_manager.close, call_session.call_id, engine=engine)

    ctx.add_shutdown_callback(_close_session_once)

    @ctx.room.on("participant_disconnected")
    def _on_participant_disconnected(p: Any) -> None:
        if getattr(p, "identity", None) == getattr(participant, "identity", None):
            logger.info("[%s] Caller disconnected (%s)", call_session.call_id, caller)
            asyncio.create_task(_close_session_once())

    # Personalised greeting using LIS patient lookup
    greeting = (
        "নমস্কার। থিঙ্কল্যাব ডায়াগনস্টিক ল্যাবরেটরিতে আপনাকে স্বাগতম। "
        "আমি থিঙ্কি, আপনার এআই সহকারী। বলুন, কীভাবে সাহায্য করতে পারি?"
    )
    try:
        patient = await asyncio.to_thread(lis.identify_patient, caller)
    except Exception as exc:
        logger.warning("[%s] Patient lookup failed for %s: %s", call_session.call_id, caller, exc)
        patient = None

    if patient:
        name = patient.get("name_bn") or patient.get("name", "")
        await asyncio.to_thread(
            session_manager.attach_patient,
            call_id=call_session.call_id,
            patient_id=patient["id"],
            name_bn=name,
            address=patient.get("address", ""),
        )
        greeting = (
            f"নমস্কার {name}। থিঙ্কল্যাব ডায়াগনস্টিক ল্যাবরেটরিতে আপনাকে স্বাগতম। "
            f"আমি থিঙ্কি, আপনার এআই সহকারী। আজ কীভাবে সাহায্য করতে পারি?"
        )

    logger.info(
        "[%s] Call joined room=%s caller=%s (deepgram=%s/%s, elevenlabs=%s)",
        call_session.call_id,
        ctx.room.name,
        caller,
        settings.deepgram_model,
        settings.deepgram_language,
        settings.elevenlabs_model_id,
    )

    session = AgentSession(
        vad=vad,
        stt=deepgram.STT(
            api_key=settings.deepgram_api_key,
            model=settings.deepgram_model,
            language=settings.deepgram_language,
            interim_results=True,
            punctuate=True,
            smart_format=True,
            filler_words=False,
        ),
        tts=_build_elevenlabs_tts(),
        allow_interruptions=True,
        min_endpointing_delay=0.5,
        max_endpointing_delay=2.5,
        min_interruption_duration=0.4,
    )

    agent = ThinkLabAgent(
        ctx=ctx,
        engine=engine,
        call_session=call_session,
    )

    await session.start(agent=agent, room=ctx.room)

    await asyncio.to_thread(call_session.add_turn, "assistant", greeting)
    greeting_tts = normalize_bengali_for_tts(greeting)
    await session.say(greeting_tts, allow_interruptions=True)


if __name__ == "__main__":
    _setup_logging()
    cli.run_app(server)
