# """
# telephony.py — FastAPI webhook server for the ThinkLab phone-call agent.

# All telephony mechanics (Twilio REST + TwiML) live in phone_call_service.py;
# this file only exposes the HTTP surface both Twilio and the agent need:

# Routes
# ──────
#   POST /webhook/call/inbound           Twilio voice webhook when a patient
#                                        dials the Twilio number.
#   POST /webhook/call/gather/{call_id}  Twilio posts the caller's speech
#                                        transcript (SpeechResult) here after
#                                        each assistant turn; recordings
#                                        (RecordingUrl) are still accepted as a
#                                        fallback path.
#   POST /webhook/call/status            Twilio status callback (call ended).
#   POST /webhook/call/outbound-flow     Twilio hits this when an outbound
#                                        (reminder / manual) call is answered.

#   GET  /audio/{filename}               Public MP3s for TwiML <Play>.
#   GET  /        , /health              Service info / readiness.
#   GET  /admin/sessions                 Active call sessions.
#   POST /admin/call                     Trigger an immediate outbound call.
#   POST /admin/reminders/scan           Force one reminder-engine scan.
#   POST /admin/reload-kb                Hot-reload the RAG knowledge base.

# Conversation loop (identical for inbound and outbound calls):
#   webhook → session bootstrap + personalised Bengali greeting (ElevenLabs)
#   → TwiML <Gather input="speech"> plays it as a nested <Play> prompt that
#   the caller can barge into → gather webhook receives SpeechResult →
#   intent → ConversationEngine (Gemini + LIS + actions) → ElevenLabs reply
#   → speech gather again … until farewell/escalation → play + hang up.
# """

# from __future__ import annotations

# import json
# import logging
# import os
# import tempfile
# import threading
# import time
# from contextlib import asynccontextmanager
# from datetime import datetime

# from fastapi import BackgroundTasks, Depends, FastAPI, Form, Header, HTTPException, Request
# from fastapi.responses import PlainTextResponse, Response
# from fastapi.staticfiles import StaticFiles

# import db
# import phone_call_service as calls
# from config import settings
# from conversation_engine import ConversationEngine
# from elevenlabs_tts import ElevenLabsTTSEngine
# from intent_classifier import preload as preload_classifier
# from lis_service import LISService
# from rag_implement import PolicyRAG
# from session_manager import session_manager

# logger = logging.getLogger(__name__)

# os.makedirs("logs", exist_ok=True)
# logging.basicConfig(
#     level=getattr(logging, settings.log_level.upper(), logging.INFO),
#     format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
#     handlers=[
#         logging.StreamHandler(),
#         logging.FileHandler(settings.log_file, encoding="utf-8"),
#     ],
# )

# # ── Component singletons (initialised in lifespan) ──────────────────────────

# rag: PolicyRAG | None = None
# stt_model = None
# tts_engine: ElevenLabsTTSEngine | None = None
# engine: ConversationEngine | None = None
# lis = LISService()


# # ── Lifespan ──────────────────────────────────────────────────────────────────

# @asynccontextmanager
# async def lifespan(app: FastAPI):
#     global rag, stt_model, tts_engine, engine
#     logger.info("ThinkLab telephony server starting (provider=%s) …",
#                 settings.telephony_provider)

#     # Database + seed data
#     db.init_db()
#     for path, seed_fn in [
#         (settings.doctors_data_path,   db.seed_doctors),
#         (settings.tests_data_path,     db.seed_lab_tests),
#         (settings.patients_data_path,  db.seed_patients),
#     ]:
#         try:
#             with open(path, encoding="utf-8") as f:
#                 seed_fn(json.load(f))
#         except Exception as exc:
#             logger.warning("Seed %s failed: %s", path, exc)

#     # RAG
#     rag = PolicyRAG(
#         kb_path=settings.knowledge_base_path,
#         cache_path=settings.embedding_cache_path,
#     )
#     logger.info("RAG ready: %d chunks", len(rag.texts))

#     # STT
#     from faster_whisper import WhisperModel
#     try:
#         stt_model = WhisperModel(
#             settings.whisper_model,
#             device=settings.whisper_device,
#             compute_type=settings.whisper_compute_type,
#             local_files_only=True,
#         )
#     except Exception:
#         stt_model = WhisperModel(
#             settings.whisper_model,
#             device=settings.whisper_device,
#             compute_type=settings.whisper_compute_type,
#         )
#     logger.info("STT ready")

#     # Intent classifier (background warm-up)
#     threading.Thread(target=preload_classifier, daemon=True).start()

#     # TTS + conversation engine
#     tts_engine = ElevenLabsTTSEngine()
#     engine = ConversationEngine(rag=rag)
#     logger.info("Conversation engine ready")

#     # Warm external clients off the startup critical path: Twilio ends the
#     # call if the gather webhook does not return next-turn TwiML within
#     # roughly 10 seconds, so client init (Gemini ~2s) and the ElevenLabs
#     # cold connection must never happen mid-call.
#     def _warm_clients() -> None:
#         try:
#             engine.warmup()
#         except Exception as exc:
#             logger.warning("LLM warmup failed: %s", exc)
#         try:
#             tts_engine.warmup()
#         except Exception as exc:
#             logger.warning("TTS warmup failed: %s", exc)

#     threading.Thread(target=_warm_clients, daemon=True, name="client-warmup").start()

#     # Telephony sanity checks
#     if not settings.public_base_url:
#         logger.warning(
#             "PUBLIC_BASE_URL not set — Twilio cannot fetch TwiML/audio. "
#             "Start ngrok http %d and put its HTTPS URL in .env.",
#             settings.app_port,
#         )
#     if not calls.get_client().configured:
#         logger.warning(
#             "Twilio credentials incomplete — outbound calls disabled until "
#             "TWILIO_ACCOUNT_SID / TWILIO_AUTH_TOKEN / TWILIO_FROM_NUMBER are set."
#         )
#     else:
#         calls.start_reminder_loop()   # timestamp-precise 1-hour-before engine

#     # Idle session cleanup
#     threading.Thread(target=_cleanup_loop, daemon=True, name="session-cleanup").start()

#     logger.info("Telephony server ready on port %d", settings.app_port)
#     yield
#     calls.stop_reminder_loop()
#     logger.info("Telephony server shut down.")


# app = FastAPI(
#     title="ThinkLab Voice AI — Telephony",
#     version="2.0.0",
#     lifespan=lifespan,
# )

# os.makedirs(settings.tts_output_dir, exist_ok=True)
# app.mount(
#     "/audio",
#     StaticFiles(directory=settings.tts_output_dir),
#     name="audio",
# )


# # ── Helpers ───────────────────────────────────────────────────────────────────

# def _require_admin(x_api_key: str = Header(default="")):
#     if x_api_key != settings.admin_api_key:
#         raise HTTPException(status_code=403, detail="Invalid admin API key")


# def _last_digits(phone: str) -> str:
#     digits = "".join(c for c in (phone or "") if c.isdigit())
#     return digits[-10:] if len(digits) >= 10 else digits


# def _xml_response(xml_str: str) -> Response:
#     return Response(content=xml_str, media_type="application/xml")


# def _synthesise(text: str) -> str:
#     """Bengali text → public MP3 URL (empty string when TTS is unavailable).

#     Fixed phrases (reprompts, farewell, escalation) are cached so repeated
#     turns never pay the synthesis round-trip again.
#     """
#     if not tts_engine or not settings.elevenlabs_api_key or not text:
#         logger.warning("TTS unavailable — returning empty audio URL")
#         return ""
#     with _audio_cache_lock:
#         cached = _audio_cache.get(text)
#     if cached:
#         return cached
#     try:
#         path = tts_engine.speak(text)
#         url = calls.public_audio_url(os.path.basename(path))
#         with _audio_cache_lock:
#             if len(_audio_cache) >= 256:
#                 _audio_cache.pop(next(iter(_audio_cache)))
#             _audio_cache[text] = url
#         return url
#     except Exception as exc:
#         logger.error("TTS synthesis failed: %s", exc)
#         return ""


# _audio_cache: dict[str, str] = {}
# _audio_cache_lock = threading.Lock()


# def _transcribe_recording(recording_url: str) -> tuple[str, str]:
#     """Download patient recording via the call service, then Whisper STT."""
#     if not stt_model:
#         return "", "bn"
#     try:
#         audio_bytes = calls.download_recording(recording_url)
#     except Exception as exc:
#         logger.error("Recording download failed (%s): %s", recording_url, exc)
#         return "", "bn"

#     fd, wav_path = tempfile.mkstemp(suffix=".wav")
#     try:
#         os.close(fd)
#         with open(wav_path, "wb") as f:
#             f.write(audio_bytes)
#         segments, info = stt_model.transcribe(
#             wav_path,
#             beam_size=settings.whisper_beam_size,
#             vad_filter=settings.whisper_vad_filter,
#             vad_parameters=dict(min_silence_duration_ms=400, threshold=0.55),
#         )
#         text = " ".join(s.text.strip() for s in segments).strip()
#         lang = getattr(info, "language", "bn") or "bn"
#         logger.info("STT transcript: '%s' (lang=%s)", text[:100], lang)
#         return text, lang
#     except Exception as exc:
#         logger.error("STT failed: %s", exc)
#         return "", "bn"
#     finally:
#         try:
#             os.remove(wav_path)
#         except OSError:
#             pass


# def _gather_response(audio_url: str, call_id: str) -> Response:
#     """TwiML: speech <Gather> whose nested <Play> prompt the caller can interrupt."""
#     gather_url = calls.public_webhook_url(f"/webhook/call/gather/{call_id}")
#     return _xml_response(calls.build_gather_response(audio_url, gather_url))


# def _hangup_response(audio_url: str | None) -> Response:
#     return _xml_response(calls.build_hangup_response(audio_url))


# def _bootstrap_session(
#     patient_phone: str,
#     call_sid: str,
#     direction: str,
#     forced_greeting: str | None = None,
# ) -> tuple[str, str]:
#     """
#     Create the session, identify the patient, synthesise the greeting.
#     Returns (call_id, greeting_audio_url).
#     """
#     session = session_manager.create(
#         patient_phone=patient_phone,
#         direction=direction,
#         call_sid=call_sid,
#     )

#     patient = lis.identify_patient(patient_phone)
#     if patient:
#         session_manager.attach_patient(
#             call_id=session.call_id,
#             patient_id=patient["id"],
#             name_bn=patient.get("name_bn") or patient.get("name", ""),
#             address=patient.get("address", ""),
#         )
#         name = patient.get("name_bn") or patient.get("name", "")
#         greeting = forced_greeting or (
#             f"নমস্কার {name}। থিঙ্কল্যাব ডায়াগনস্টিক ল্যাবরেটরিতে আপনাকে স্বাগতম। "
#             f"আমি থিঙ্কি, আপনার এআই সহকারী। আজ কীভাবে সাহায্য করতে পারি?"
#         )
#     else:
#         greeting = forced_greeting or (
#             "নমস্কার। থিঙ্কল্যাব ডায়াগনস্টিক ল্যাবরেটরিতে আপনাকে স্বাগতম। "
#             "আমি থিঙ্কি, আপনার এআই সহকারী। বলুন, কীভাবে সাহায্য করতে পারি?"
#         )

#     session.add_turn("assistant", greeting)
#     audio_url = _synthesise(greeting)
#     logger.info("[%s] session=%s patient=%s audio=%s",
#                 session.call_id, direction, patient_phone, audio_url)
#     return session.call_id, audio_url


# def _cleanup_loop() -> None:
#     while True:
#         time.sleep(60)
#         try:
#             closed = session_manager.cleanup_idle(engine=engine)
#             if closed:
#                 logger.info("Cleanup: closed %d idle sessions", closed)
#         except Exception as exc:
#             logger.warning("Cleanup error: %s", exc)


# # ── Webhooks ──────────────────────────────────────────────────────────────────

# @app.post("/webhook/call/inbound")
# async def webhook_inbound(
#     CallSid: str = Form(default=""),
#     From: str = Form(default=""),
#     To: str = Form(default=""),
#     CallStatus: str = Form(default=""),
# ):
#     """Patient dialled the Twilio number — greet and start the gather loop."""
#     logger.info("INBOUND sid=%s from=%s to=%s status=%s",
#                 CallSid, From, To, CallStatus)
#     call_id, greeting_url = _bootstrap_session(From, CallSid, "inbound")
#     if not greeting_url:
#         return _hangup_response(None)
#     return _gather_response(greeting_url, call_id)


# @app.post("/webhook/call/outbound-flow")
# async def webhook_outbound_flow(
#     CallSid: str = Form(default=""),
#     From: str = Form(default=""),
#     To: str = Form(default=""),
#     CallStatus: str = Form(default=""),
# ):
#     """Outbound (reminder/manual) call answered — play prepared greeting."""
#     logger.info("OUTBOUND-FLOW sid=%s from=%s to=%s status=%s",
#                 CallSid, From, To, CallStatus)

#     own_digits = _last_digits(calls.get_client().from_number)
#     candidates = [p for p in (From, To) if p and _last_digits(p) != own_digits]
#     patient_phone = candidates[0] if candidates else (From or To)

#     # Reminder/manual calls stash a personalised greeting for this phone.
#     prepared = calls.take_pending_greeting(patient_phone)
#     call_id, greeting_url = _bootstrap_session(
#         patient_phone, CallSid, "outbound", forced_greeting=prepared,
#     )
#     if not greeting_url:
#         return _hangup_response(None)
#     return _gather_response(greeting_url, call_id)


# @app.post("/webhook/call/gather/{call_id}")
# async def webhook_gather(
#     call_id: str,
#     SpeechResult: str = Form(default=""),
#     Confidence: str = Form(default=""),
#     RecordingUrl: str = Form(default=""),
#     RecordingDuration: str = Form(default="0"),
#     CallSid: str = Form(default=""),
#     From: str = Form(default=""),
#     CallStatus: str = Form(default=""),
#     Digits: str = Form(default=""),
# ):
#     """Caller spoke (or paused) — transcribe, think, speak, continue or end."""
#     logger.info("[%s] GATHER speech=%r confidence=%s dur=%ss url=%s",
#                 call_id, (SpeechResult or "")[:60], Confidence,
#                 RecordingDuration, RecordingUrl)

#     session = session_manager.get(call_id)
#     if session is None:
#         logger.error("Session %s not found in gather", call_id)
#         return _hangup_response(None)

#     def reprompt(msg: str) -> Response:
#         return _gather_response(_synthesise(msg), call_id)

#     try:
#         duration = int(float(RecordingDuration or 0))
#     except ValueError:
#         duration = 0

#     speech = (SpeechResult or "").strip()
#     turn_started = time.time()
#     if speech:
#         # <Gather input="speech"> path: Twilio already transcribed the
#         # utterance in the configured language (TWILIO_SPEECH_LANGUAGE).
#         user_text = speech
#     elif RecordingUrl and duration >= 1:
#         # Legacy <Record> path: download the recording and run Whisper.
#         user_text, _lang = _transcribe_recording(RecordingUrl)
#     else:
#         return reprompt("দুঃখিত, আপনার কথা শুনতে পাইনি। আবার বলুন।")

#     if not user_text:
#         return reprompt("দুঃখিত, বুঝতে পারিনি। আবার একটু বলবেন?")

#     reply_bn = engine.reply(session, user_text)  # type: ignore[union-attr]

#     if session.is_escalated:
#         logger.warning("[%s] escalated: %s", call_id, session.escalation_reason)
#         db.log_action(call_id, "escalate", {"reason": session.escalation_reason})
#         session_manager.close(call_id, engine=engine)
#         logger.info("[%s] turn completed in %.2fs (escalated)",
#                     call_id, time.time() - turn_started)
#         return _hangup_response(_synthesise(
#             "আপনার কথা শুনে মনে হচ্ছে এটি একটি জরুরি পরিস্থিতি। "
#             "অনুগ্রহ করে এখনই নিকটতম হাসপাতালের জরুরি বিভাগে যান। ধন্যবাদ।"
#         ))

#     if session.is_closed:
#         session_manager.close(call_id, engine=engine)
#         logger.info("[%s] turn completed in %.2fs (farewell)",
#                     call_id, time.time() - turn_started)
#         return _hangup_response(_synthesise(reply_bn))

#     audio_url = _synthesise(reply_bn)
#     if not audio_url:
#         logger.error("[%s] TTS failed — continuing conversation silently", call_id)
#     logger.info("[%s] turn completed in %.2fs (continuing)",
#                 call_id, time.time() - turn_started)
#     return _gather_response(audio_url, call_id)


# @app.post("/webhook/call/status")
# async def webhook_status(
#     background_tasks: BackgroundTasks,
#     CallSid: str = Form(default=""),
#     CallStatus: str = Form(default=""),
#     From: str = Form(default=""),
#     To: str = Form(default=""),
#     Duration: str = Form(default="0"),
# ):
#     """Call ended — close session and persist the summary in the background."""
#     logger.info("STATUS sid=%s status=%s duration=%ss",
#                 CallSid, CallStatus, Duration)
#     session = session_manager.get_by_sid(CallSid)
#     if session and not session.is_closed:
#         background_tasks.add_task(
#             session_manager.close, session.call_id, engine=engine,
#         )
#     return PlainTextResponse("OK")


# # ── Info / admin routes ───────────────────────────────────────────────────────

# @app.get("/")
# async def root():
#     return {
#         "service": "ThinkLab Voice AI — Telephony",
#         "status": "running",
#         "provider": settings.telephony_provider,
#         "health": "/health",
#         "webhooks": [
#             "/webhook/call/inbound",
#             "/webhook/call/outbound-flow",
#             "/webhook/call/status",
#         ],
#     }


# @app.get("/health")
# async def health():
#     return {
#         "status": "ok",
#         "timestamp": datetime.utcnow().isoformat(),
#         "provider": settings.telephony_provider,
#         "twilio_configured": calls.get_client().configured,
#         "rag_chunks": len(rag.texts) if rag else 0,
#         "stt_ready": stt_model is not None,
#         "tts_ready": tts_engine is not None,
#         "engine_ready": engine is not None,
#         "active_sessions": session_manager.stats()["active_sessions"],
#     }


# @app.get("/admin/sessions", dependencies=[Depends(_require_admin)])
# async def admin_sessions():
#     return session_manager.stats()


# @app.post("/admin/call", dependencies=[Depends(_require_admin)])
# async def admin_make_call(request: Request):
#     """Immediate outbound call: {"phone": "+91…", "greeting": "optional"}."""
#     body = await request.json()
#     phone = body.get("phone", "")
#     if not phone:
#         raise HTTPException(status_code=400, detail="phone is required")
#     try:
#         result = calls.call_patient(
#             phone=phone,
#             greeting=body.get("greeting") or None,
#             purpose=body.get("purpose", "manual"),
#         )
#         return {"status": "triggered", "result": result}
#     except Exception as exc:
#         raise HTTPException(status_code=502, detail=str(exc))


# @app.post("/admin/reminders/scan", dependencies=[Depends(_require_admin)])
# async def admin_scan_reminders():
#     """Force one reminder-engine pass (useful while testing)."""
#     placed = calls.scan_reminders_once_for_test()
#     return {"status": "scanned", "calls_placed": placed}


# @app.post("/admin/reload-kb", dependencies=[Depends(_require_admin)])
# async def admin_reload_kb():
#     if rag is None:
#         raise HTTPException(status_code=503, detail="RAG not initialised")
#     rag.reload()
#     info = rag.info()
#     return {"status": "reloaded", "chunks": info["n_chunks"],
#             "fingerprint": info["fingerprint"]}


# # ── Entry point ───────────────────────────────────────────────────────────────

# if __name__ == "__main__":
#     import uvicorn
#     uvicorn.run(
#         "telephony:app",
#         host=settings.app_host,
#         port=settings.app_port,
#         reload=False,
#         log_level=settings.log_level.lower(),
#     )
