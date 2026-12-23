"""
main.py — ThinkLab Voice AI — unified entry point.

Usage
─────
  python main.py              → Gradio demo UI  (default, for local testing)
  python main.py --mode demo  → same as above
  python main.py --mode call  → Production telephony server (FastAPI + Twilio)

The telephony server is the production path.
The Gradio demo is for local development without a phone.

Wires together every component:
  Faster-Whisper STT  →  IntentClassifier  →  ConversationEngine (Gemini)
  →  LISService  →  ElevenLabs TTS  →  Gradio audio output

Startup sequence
─────────────────
  1. Initialise logging
  2. Init DB (create tables, seed doctors/tests/patients from JSON)
  3. Load PolicyRAG (or restore from embedding cache)
  4. Load Faster-Whisper STT
  5. Preload intent classifier (Qwen)
  6. Warm up ElevenLabs TTS connection
  7. Build ConversationEngine
  8. Launch Gradio Blocks UI

Gradio UI layout
─────────────────
  • Continuous microphone stream  (VAD → STT → LLM → TTS)
  • Chatbot conversation display
  • Auto-playing Bengali audio reply
  • Sidebar: session stats, action log, KB info
  • Admin tab: seed data controls, RAG search test, session viewer
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
import wave
from datetime import datetime
import gradio as gr

import numpy as np

# ── Bootstrap logging before any local imports ───────────────────────────────
os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/thinklab.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

# ── Local imports ─────────────────────────────────────────────────────────────
from config import settings
import db
from rag_implement import PolicyRAG
from intent_classifier import preload as preload_classifier
from conversation_engine import ConversationEngine
from session_manager import session_manager
from elevenlabs_tts import ElevenLabsTTSEngine
from lis_service import LISService

# ── 1. Database ───────────────────────────────────────────────────────────────

def _init_database() -> None:
    logger.info("Initialising database …")
    db.init_db()

    # Seed from JSON files
    try:
        with open(settings.doctors_data_path, encoding="utf-8") as f:
            doctors = json.load(f)
        db.seed_doctors(doctors)
    except Exception as exc:
        logger.warning("Could not seed doctors: %s", exc)

    try:
        with open(settings.tests_data_path, encoding="utf-8") as f:
            tests = json.load(f)
        db.seed_lab_tests(tests)
    except Exception as exc:
        logger.warning("Could not seed lab tests: %s", exc)

    try:
        with open(settings.patients_data_path, encoding="utf-8") as f:
            patients = json.load(f)
        db.seed_patients(patients)
    except Exception as exc:
        logger.warning("Could not seed patients: %s", exc)

    logger.info("Database ready")


# ── 2. RAG ────────────────────────────────────────────────────────────────────

def _init_rag() -> PolicyRAG:
    logger.info("Loading knowledge base and embeddings …")
    rag = PolicyRAG(
        kb_path=settings.knowledge_base_path,
        cache_path=settings.embedding_cache_path,
    )
    info = rag.info()
    logger.info(
        "RAG ready: %d chunks, dim=%d, model=%s",
        info["n_chunks"], info["embedding_dim"], info["model"],
    )
    return rag


# ── 3. STT ────────────────────────────────────────────────────────────────────

def _init_stt():
    logger.info("Loading Faster-Whisper (%s) …", settings.whisper_model)
    from faster_whisper import WhisperModel
    try:
        model = WhisperModel(
            settings.whisper_model,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
            local_files_only=True,
        )
    except Exception:
        model = WhisperModel(
            settings.whisper_model,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
        )
    logger.info("STT ready")
    return model


# ── Global singletons (initialised in main) ───────────────────────────────────

rag: PolicyRAG | None = None
stt_model = None
tts_engine: ElevenLabsTTSEngine | None = None
engine: ConversationEngine | None = None
lis = LISService()


# ── Audio helpers ─────────────────────────────────────────────────────────────

def _save_wav(audio_np: np.ndarray, sample_rate: int) -> str:
    """Write a float32 / int16 numpy array to a temporary WAV file."""
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    if audio_np.dtype != np.int16:
        audio_np = np.clip(audio_np, -1.0, 1.0)
        audio_np = (audio_np * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_np.tobytes())
    return path


def _transcribe(wav_path: str) -> tuple[str, str]:
    """
    Run Faster-Whisper on a WAV file.
    Returns (transcript_text, detected_language).
    """
    if stt_model is None:
        return "", "unknown"
    segments, info = stt_model.transcribe(
        wav_path,
        beam_size=settings.whisper_beam_size,
        vad_filter=settings.whisper_vad_filter,
        vad_parameters=dict(min_silence_duration_ms=400, threshold=0.55),
    )
    text = " ".join(s.text.strip() for s in segments).strip()
    lang = getattr(info, "language", "bn") or "bn"
    return text, lang


# ── Voice pipeline ────────────────────────────────────────────────────────────

def _voice_turn(
    wav_path: str,
    call_id: str,
) -> tuple[str, str, str | None]:
    """
    One full voice turn:
      WAV → STT → ConversationEngine → TTS
    Returns (user_text, bot_reply_bn, audio_path_or_None).
    """
    user_text, lang = _transcribe(wav_path)
    if not user_text:
        return "", "", None

    session = session_manager.get(call_id)
    if session is None:
        logger.error("Session %s not found", call_id)
        return user_text, "দুঃখিত, সেশন পাওয়া যায়নি।", None

    # Generate reply
    reply_bn = engine.reply(session, user_text)  # type: ignore[union-attr]

    # Synthesise TTS
    audio_path: str | None = None
    if tts_engine and reply_bn:
        try:
            audio_path = tts_engine.speak(reply_bn)
        except Exception as exc:
            logger.warning("TTS failed: %s", exc)

    return user_text, reply_bn, audio_path


# ── Streaming VAD pipeline ────────────────────────────────────────────────────

_VAD_RMS_THRESHOLD  = 0.03   # energy threshold for speech detection
_VAD_SPEECH_CHUNKS  = 2      # consecutive chunks above threshold → speaking
_VAD_SILENCE_CHUNKS = 3      # consecutive silent chunks after speech → end


def stream_voice_chat(stream_state, audio_chunk, chatbot_history, call_id_state):
    """
    Gradio streaming callback.
    Accumulates audio chunks, detects speech/silence via RMS VAD,
    triggers a full voice turn when a pause is detected.
    """

    # Initialise stream state
    if stream_state is None:
        stream_state = {
            "chunks": [],
            "speaking": False,
            "speech_chunks": 0,
            "silence_chunks": 0,
        }
    chatbot_history = chatbot_history or []

    if audio_chunk is None:
        return stream_state, chatbot_history, None, call_id_state

    sr, data = audio_chunk
    if data.ndim > 1:
        data = data.mean(axis=1)

    # Normalise to float32
    if data.dtype == np.int16:
        float_data = data.astype(np.float32) / 32768.0
    else:
        float_data = data.astype(np.float32)

    rms = float(np.sqrt(np.mean(np.square(float_data))))

    # ── Voice activity detection ──────────────────────────────────────────────
    if rms > _VAD_RMS_THRESHOLD:
        stream_state["speech_chunks"] += 1
        stream_state["silence_chunks"] = 0
        stream_state["chunks"].append(float_data)
        if stream_state["speech_chunks"] >= _VAD_SPEECH_CHUNKS:
            stream_state["speaking"] = True
        return stream_state, chatbot_history, gr.update(), call_id_state

    if not stream_state["speaking"]:
        # Pre-speech silence — keep buffering minimally
        stream_state["speech_chunks"] = 0
        return stream_state, chatbot_history, gr.update(), call_id_state

    # In speech, accumulate trailing silence
    stream_state["chunks"].append(float_data)
    stream_state["silence_chunks"] += 1

    if stream_state["silence_chunks"] < _VAD_SILENCE_CHUNKS:
        return stream_state, chatbot_history, gr.update(), call_id_state

    # ── End of utterance — process ────────────────────────────────────────────
    full_audio = np.concatenate(stream_state["chunks"])

    # Reset VAD state (keep call_id via call_id_state)
    stream_state = {
        "chunks": [],
        "speaking": False,
        "speech_chunks": 0,
        "silence_chunks": 0,
    }

    wav_path = _save_wav(full_audio, sr)
    call_id = call_id_state

    try:
        user_text, reply_bn, audio_path = _voice_turn(wav_path, call_id)
    finally:
        try:
            os.remove(wav_path)
        except OSError:
            pass

    if not user_text:
        return stream_state, chatbot_history, gr.update(), call_id_state

    chatbot_history.append((user_text, reply_bn))
    return stream_state, chatbot_history, audio_path, call_id_state


# ── Recorded-mic fallback (full-blob path) ────────────────────────────────────

def _ensure_session(phone_value: str, call_id_state: str) -> str:
    """Reuse the active session, or bootstrap one for the given phone."""
    if call_id_state and session_manager.get(call_id_state):
        return call_id_state
    phone = (phone_value or "").strip() or settings.test_patient_phone or "+910000000000"
    session = session_manager.create(patient_phone=phone, direction="inbound")
    patient = lis.identify_patient(phone)
    if patient:
        session_manager.attach_patient(
            call_id=session.call_id,
            patient_id=patient["id"],
            name_bn=patient.get("name_bn") or patient.get("name", ""),
            address=patient.get("address", ""),
        )
    return session.call_id


def mic_recording_done(audio_blob, chatbot_history, call_id_state, phone_value):
    """
    Non-streaming fallback: fires when the user stops recording.
    `audio_blob` is (sample_rate, numpy array) because the Audio component
    uses type="numpy". Writes a WAV, runs the same voice pipeline
    (STT → engine → TTS), and clears the recorder for the next turn.
    """

    chatbot_history = chatbot_history or []
    if audio_blob is None:
        return chatbot_history, None, call_id_state, gr.update(value=None)

    try:
        sample_rate, data = audio_blob
    except Exception:
        return chatbot_history, None, call_id_state, gr.update(value=None)

    if data is None or getattr(data, "size", 0) == 0:
        return chatbot_history, None, call_id_state, gr.update(value=None)
    if data.ndim > 1:
        data = data.mean(axis=1)

    call_id = _ensure_session(phone_value, call_id_state)
    wav_path = _save_wav(data, int(sample_rate))
    try:
        user_text, reply_bn, audio_path = _voice_turn(wav_path, call_id)
    finally:
        try:
            os.remove(wav_path)
        except OSError:
            pass

    if user_text:
        chatbot_history.append((user_text, reply_bn))
    return chatbot_history, audio_path, call_id, gr.update(value=None)


# ── Text-only chat (for testing without mic) ─────────────────────────────────

def text_chat(user_text: str, chatbot_history, call_id_state):
    """Process a typed message through the full pipeline (no STT)."""

    chatbot_history = chatbot_history or []
    if not user_text.strip():
        return "", chatbot_history, None, call_id_state

    call_id = call_id_state
    session = session_manager.get(call_id)
    if session is None:
        return "", chatbot_history, None, call_id_state

    reply_bn = engine.reply(session, user_text)  # type: ignore[union-attr]

    audio_path = None
    if tts_engine and reply_bn:
        try:
            audio_path = tts_engine.speak(reply_bn)
        except Exception as exc:
            logger.warning("TTS failed: %s", exc)

    chatbot_history.append((user_text, reply_bn))
    return "", chatbot_history, audio_path, call_id_state


# ── Session lifecycle (Gradio) ────────────────────────────────────────────────

def start_session(phone_number: str):
    """Create a new demo session and optionally identify the patient."""
    phone = phone_number.strip() or settings.test_patient_phone or "+910000000000"

    session = session_manager.create(
        patient_phone=phone,
        direction="inbound",
        call_sid=None,
    )

    # Identify patient
    patient = lis.identify_patient(phone)
    if patient:
        session_manager.attach_patient(
            call_id=session.call_id,
            patient_id=patient["id"],
            name_bn=patient.get("name_bn") or patient.get("name", ""),
            address=patient.get("address", ""),
        )
        greeting = (
            f"নমস্কার {patient.get('name_bn') or patient.get('name', '')}। "
            f"থিঙ্কল্যাব ডায়াগনস্টিক ল্যাবরেটরিতে আপনাকে স্বাগতম। "
            f"আমি থিঙ্কি, আপনার AI সহকারী। আজ কীভাবে সাহায্য করতে পারি?"
        )
    else:
        greeting = (
            "নমস্কার। থিঙ্কল্যাব ডায়াগনস্টিক ল্যাবরেটরিতে আপনাকে স্বাগতম। "
            "আমি থিঙ্কি, আপনার AI সহকারী। বলুন, কীভাবে সাহায্য করতে পারি?"
        )

    session.add_turn("assistant", greeting)

    # Synthesise greeting
    greeting_audio = None
    if tts_engine:
        try:
            greeting_audio = tts_engine.speak(greeting)
        except Exception as exc:
            logger.warning("Greeting TTS failed: %s", exc)

    initial_history = [("", greeting)]
    return (
        session.call_id,          # call_id_state
        initial_history,          # chatbot
        greeting_audio,           # audio
        f"✅ Session: {session.call_id}",  # status label
    )


def end_session(call_id_state):
    """Close the current demo session."""
    if not call_id_state:
        return "No active session.", [], None, ""

    session_manager.close(
        call_id=call_id_state,
        engine=engine,
    )
    return (
        "",           # call_id_state cleared
        [],           # chatbot cleared
        None,         # audio cleared
        "✅ Session ended.",
    )


def get_session_stats(call_id_state) -> str:
    if not call_id_state:
        return "No active session."
    session = session_manager.get(call_id_state)
    if not session:
        return "Session not found."
    actions = session.get_action_log()
    lines = [
        f"**Call ID:** {session.call_id}",
        f"**Phone:** {session.patient_phone or 'unknown'}",
        f"**Patient:** {session.patient_name_bn or 'unidentified'}",
        f"**Turns:** {session.turn_index}",
        f"**Duration:** {session.duration_secs}s",
        f"**Escalated:** {'Yes ⚠️' if session.is_escalated else 'No'}",
        f"**Last intent:** {session.last_intent}",
        "",
        "**Actions taken:**",
    ]
    if actions:
        for a in actions:
            status = "✅" if a.get("success") else "❌"
            lines.append(f"  {status} {a['action_type']}")
    else:
        lines.append("  None yet")
    return "\n".join(lines)


# ── Admin helpers ─────────────────────────────────────────────────────────────

def admin_rag_search(query: str) -> str:
    if not query.strip() or rag is None:
        return "Enter a query."
    results = rag.search_with_scores(query, top_k=3, min_score=0.0)
    if not results:
        return "No results."
    lines = []
    for chunk, score in results:
        lines.append(f"**Score: {score:.3f}**\n{chunk}\n")
    return "\n---\n".join(lines)


def admin_reload_kb() -> str:
    if rag is None:
        return "RAG not initialised."
    rag.reload()
    info = rag.info()
    return f"✅ KB reloaded: {info['n_chunks']} chunks, fingerprint={info['fingerprint']}"


def admin_all_sessions() -> str:
    stats = session_manager.stats()
    if not stats["active_sessions"]:
        return "No active sessions."
    lines = [f"**Active sessions: {stats['active_sessions']}**\n"]
    for s in stats["sessions"]:
        lines.append(
            f"- {s['call_id']} | {s['phone']} | "
            f"{s['turns']} turns | {s['duration_secs']}s"
        )
    return "\n".join(lines)


def admin_normalizer_test(text: str) -> str:
    from bengali_normalizer import normalize_bengali_for_tts
    if not text.strip():
        return ""
    return normalize_bengali_for_tts(text)


# ── Gradio UI ─────────────────────────────────────────────────────────────────

def build_ui():

    with gr.Blocks(
        title="ThinkLab Voice AI",
        theme=gr.themes.Soft(primary_hue="blue"),
        css=".gradio-container { max-width: 1200px !important; }",
    ) as demo:

        gr.Markdown(
            "# 🏥 ThinkLab Voice AI Receptionist\n"
            "Bengali-language AI assistant for ThinkLab Diagnostic Laboratory.\n"
            "Speak naturally — the assistant understands Bengali and English."
        )

        # ── Shared state ──────────────────────────────────────────────────────
        call_id_state = gr.State("")
        stream_state  = gr.State(None)

        # ── Main tab ──────────────────────────────────────────────────────────
        with gr.Tab("🎙️ Voice Chat"):
            with gr.Row():
                with gr.Column(scale=3):
                    chatbot = gr.Chatbot(
                        label="Conversation",
                        height=500,
                        bubble_full_width=False,
                    )
                    audio_out = gr.Audio(
                        autoplay=True,
                        label="Assistant Reply (Bengali)",
                        show_download_button=False,
                    )

                with gr.Column(scale=1):
                    phone_input = gr.Textbox(
                        label="Patient Phone (demo)",
                        placeholder="+919000000001",
                        value=settings.test_patient_phone or "",
                    )
                    start_btn = gr.Button("📞 Start Call", variant="primary")
                    end_btn   = gr.Button("🔴 End Call",   variant="stop")
                    status_lbl = gr.Markdown("No active session.")

                    gr.Markdown("---")
                    session_stats = gr.Markdown("Session stats will appear here.")
                    refresh_stats_btn = gr.Button("🔄 Refresh Stats")

            gr.Markdown(
                "### 🎤 Continuous Voice Input\n"
                "Press the mic, speak, then pause — the assistant replies "
                "automatically. Grant microphone permission when the browser asks; "
                "open the page via `http://localhost:8000` (mic access is blocked "
                "on non-localhost origins)."
            )
            mic_input = gr.Audio(
                sources=["microphone"],
                streaming=True,
                type="numpy",
                label="Speak and pause — assistant replies automatically",
            )

            gr.Markdown("### ⌨️ Text Input (no mic needed)")
            with gr.Row():
                text_input = gr.Textbox(
                    placeholder="Type a message in Bengali or English …",
                    label="",
                    scale=4,
                    show_label=False,
                )
                send_btn = gr.Button("Send", scale=1)

        # ── Admin tab ─────────────────────────────────────────────────────────
        with gr.Tab("⚙️ Admin"):
            gr.Markdown("## Knowledge Base")
            with gr.Row():
                rag_query = gr.Textbox(label="RAG search query", scale=3)
                rag_search_btn = gr.Button("Search", scale=1)
            rag_results = gr.Markdown()
            reload_kb_btn = gr.Button("🔄 Reload Knowledge Base")
            reload_kb_out = gr.Markdown()

            gr.Markdown("## Normalizer Test")
            with gr.Row():
                norm_input = gr.Textbox(label="Input text", scale=3)
                norm_btn   = gr.Button("Normalise", scale=1)
            norm_output = gr.Textbox(label="Normalised output", interactive=False)

            gr.Markdown("## Active Sessions")
            sessions_btn = gr.Button("🔄 Refresh Sessions")
            sessions_out = gr.Markdown()

        # ── Event wiring ──────────────────────────────────────────────────────

        # Start / end session
        start_btn.click(
            fn=start_session,
            inputs=[phone_input],
            outputs=[call_id_state, chatbot, audio_out, status_lbl],
        )
        end_btn.click(
            fn=end_session,
            inputs=[call_id_state],
            outputs=[call_id_state, chatbot, audio_out, status_lbl],
        )

        # Session stats
        refresh_stats_btn.click(
            fn=get_session_stats,
            inputs=[call_id_state],
            outputs=[session_stats],
        )

        # Microphone — primary path: streaming chunks through the VAD pipeline
        mic_input.stream(
            fn=stream_voice_chat,
            inputs=[stream_state, mic_input, chatbot, call_id_state],
            outputs=[stream_state, chatbot, audio_out, call_id_state],
            api_name="mic_stream",
        )

        # Microphone — fallback path: full recording blob processed on stop
        mic_input.stop_recording(
            fn=mic_recording_done,
            inputs=[mic_input, chatbot, call_id_state, phone_input],
            outputs=[chatbot, audio_out, call_id_state, mic_input],
            api_name="mic_recorded",
        )

        # Text input
        send_btn.click(
            fn=text_chat,
            inputs=[text_input, chatbot, call_id_state],
            outputs=[text_input, chatbot, audio_out, call_id_state],
        )
        text_input.submit(
            fn=text_chat,
            inputs=[text_input, chatbot, call_id_state],
            outputs=[text_input, chatbot, audio_out, call_id_state],
        )

        # Admin
        rag_search_btn.click(
            fn=admin_rag_search,
            inputs=[rag_query],
            outputs=[rag_results],
        )
        reload_kb_btn.click(
            fn=admin_reload_kb,
            outputs=[reload_kb_out],
        )
        norm_btn.click(
            fn=admin_normalizer_test,
            inputs=[norm_input],
            outputs=[norm_output],
        )
        sessions_btn.click(
            fn=admin_all_sessions,
            outputs=[sessions_out],
        )

    # Streaming mic events only deliver audio chunks when the app is queued.
    demo.queue()
    return demo


# ── Background idle-session cleanup ──────────────────────────────────────────

def _start_cleanup_thread() -> None:
    def _loop():
        while True:
            time.sleep(60)
            try:
                closed = session_manager.cleanup_idle(engine=engine)
                if closed:
                    logger.info("Cleanup: closed %d idle sessions", closed)
            except Exception as exc:
                logger.warning("Cleanup error: %s", exc)

    t = threading.Thread(target=_loop, daemon=True, name="session-cleanup")
    t.start()
    logger.info("Session cleanup thread started (interval=60s)")


# ── Entry point ───────────────────────────────────────────────────────────────

def _run_demo():
    """Launch the Gradio demo UI for local testing."""
    global rag, stt_model, tts_engine, engine

    logger.info("=" * 60)
    logger.info("ThinkLab Voice AI — DEMO MODE starting …")
    logger.info("=" * 60)

    _init_database()
    rag       = _init_rag()
    stt_model = _init_stt()

    threading.Thread(
        target=preload_classifier, daemon=True, name="intent-preload"
    ).start()

    tts_engine = ElevenLabsTTSEngine()
    if settings.elevenlabs_api_key:
        threading.Thread(
            target=tts_engine.warmup, daemon=True, name="tts-warmup"
        ).start()
    else:
        logger.warning(
            "ELEVENLABS_API_KEY not set — TTS disabled. Set it in .env."
        )

    engine = ConversationEngine(rag=rag)
    logger.info("Conversation engine ready")

    _start_cleanup_thread()

    logger.info("Launching Gradio UI on %s:%d", settings.app_host, settings.app_port)
    demo = build_ui()
    demo.launch(
        server_name=settings.app_host,
        server_port=settings.app_port,
        share=False,
        show_error=True,
    )


def _run_telephony():
    """Launch the FastAPI telephony server for real phone calls."""
    import uvicorn
    logger.info("=" * 60)
    logger.info("ThinkLab Voice AI — TELEPHONY MODE starting …")
    logger.info("Public URL: %s", settings.public_base_url or "NOT SET — set PUBLIC_BASE_URL in .env")
    logger.info("=" * 60)

    if not settings.public_base_url:
        logger.warning(
            "PUBLIC_BASE_URL is not set. "
            "Twilio cannot reach your webhooks. "
            "Run: ngrok http %d  then set PUBLIC_BASE_URL in .env",
            settings.app_port,
        )

    uvicorn.run(
        "telephony:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=False,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="ThinkLab Voice AI")
    parser.add_argument(
        "--mode",
        choices=["demo", "call"],
        default="demo",
        help=(
            "demo → Gradio UI for local testing (default)\n"
            "call → FastAPI telephony server for real phone calls via Twilio"
        ),
    )
    args = parser.parse_args()

    if args.mode == "call":
        _run_telephony()
    else:
        _run_demo()
