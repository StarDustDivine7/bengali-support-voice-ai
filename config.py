from __future__ import annotations

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    # ── App ──────────────────────────────────────────────────────────────────
    app_name: str = os.getenv("APP_NAME", "ThinkLab Voice AI")
    app_env: str = os.getenv("APP_ENV", "development")
    app_host: str = os.getenv("APP_HOST", "0.0.0.0")
    app_port: int = int(os.getenv("APP_PORT", "8000"))
    app_timezone: str = os.getenv("APP_TIMEZONE", "Asia/Kolkata")
    default_language: str = os.getenv("DEFAULT_LANGUAGE", "bn-IN")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    log_file: str = os.getenv("LOG_FILE", "logs/thinklab.log")

    # ── LLM — Gemini (primary conversation engine) ───────────────────────────
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    gemini_temperature: float = float(os.getenv("GEMINI_TEMPERATURE", "0.4"))
    gemini_max_output_tokens: int = int(
        os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "512")
    )

    # ── LLM — Groq (fallback / ultra-low latency) ────────────────────────────
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")

    # ── Local Qwen (intent classifier only) ──────────────────────────────────
    qwen_model_id: str = os.getenv(
        "QWEN_MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct"
    )
    qwen_adapter_path: str = os.getenv(
        "QWEN_ADAPTER_PATH", "outputs/checkpoint-500"
    )
    intent_classifier_enabled: bool = (
        os.getenv("INTENT_CLASSIFIER_ENABLED", "true").lower() == "true"
    )

    # ── STT — Faster-Whisper ─────────────────────────────────────────────────
    whisper_model: str = os.getenv("WHISPER_MODEL", "base")
    whisper_device: str = os.getenv("WHISPER_DEVICE", "cpu")
    whisper_compute_type: str = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
    whisper_beam_size: int = int(os.getenv("WHISPER_BEAM_SIZE", "5"))
    whisper_vad_filter: bool = (
        os.getenv("WHISPER_VAD_FILTER", "true").lower() == "true"
    )

    # ── TTS — ElevenLabs ─────────────────────────────────────────────────────
    elevenlabs_api_key: str = os.getenv("ELEVENLABS_API_KEY", "")
    elevenlabs_voice_id: str = os.getenv(
        "ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb"
    )
    elevenlabs_model_id: str = os.getenv("ELEVENLABS_MODEL_ID", "eleven_v3")
    elevenlabs_stability: float = float(
        os.getenv("ELEVENLABS_STABILITY", "0.5")
    )
    elevenlabs_similarity_boost: float = float(
        os.getenv("ELEVENLABS_SIMILARITY_BOOST", "0.75")
    )
    tts_output_dir: str = os.getenv("TTS_OUTPUT_DIR", "audio_outputs")

    # ── Telephony — provider switch (only phone_call_service.py cares) ────────
    telephony_provider: str = os.getenv("TELEPHONY_PROVIDER", "twilio")

    # ── telephony — Twilio (active phone-call provider) ──────────────────────
    twilio_account_sid: str = os.getenv("TWILIO_ACCOUNT_SID", "")
    twilio_auth_token: str = os.getenv("TWILIO_AUTH_TOKEN", "")
    twilio_from_number: str = os.getenv("TWILIO_FROM_NUMBER", "")
    # Trial accounts reject StatusCallback/TimeLimit/Timeout ("code 0").
    # Keep them off until the account is upgraded; flip to true then.
    twilio_optional_params: bool = (
        os.getenv("TWILIO_OPTIONAL_PARAMS", "false").lower() == "true"
    )
    # Public HTTPS URL of this server that Twilio fetches TwiML/audio
    # from (ngrok URL while developing).
    public_base_url: str = os.getenv("PUBLIC_BASE_URL", "")
    # BCP-47 tag passed to <Gather input="speech"> so Twilio's speech
    # recognition understands the caller's language (Bengali, India).
    twilio_speech_language: str = os.getenv(
        "TWILIO_SPEECH_LANGUAGE", "bn-IN"
    )

    # ── telephony — SIP Trunk (local Asterisk + Linphone / Airtel SIP) ───────
    sip_trunk_mode: str = os.getenv("SIP_TRUNK_MODE", "asterisk_local")  # asterisk_local | airtel_sip
    sip_trunk_host: str = os.getenv("SIP_TRUNK_HOST", "127.0.0.1")
    sip_trunk_port: int = int(os.getenv("SIP_TRUNK_PORT", "5060"))
    sip_trunk_username: str = os.getenv("SIP_TRUNK_USERNAME", "thinklab")
    sip_trunk_password: str = os.getenv("SIP_TRUNK_PASSWORD", "")
    sip_trunk_from_number: str = os.getenv("SIP_TRUNK_FROM_NUMBER", "1001")
    sip_trunk_endpoint: str = os.getenv("SIP_TRUNK_ENDPOINT", "linphone")  # PJSIP endpoint name
    sip_trunk_context: str = os.getenv("SIP_TRUNK_CONTEXT", "thinklab-ai")
    # Asterisk REST Interface (ARI) for local Asterisk control
    asterisk_ari_url: str = os.getenv("ASTERISK_ARI_URL", "http://127.0.0.1:8088/ari")
    asterisk_ari_user: str = os.getenv("ASTERISK_ARI_USER", "thinklab")
    asterisk_ari_password: str = os.getenv("ASTERISK_ARI_PASSWORD", "thinklab")
    asterisk_ari_app: str = os.getenv("ASTERISK_ARI_APP", "thinklab-ai")

    # ── LiveKit self-hosted SIP + Agents ─────────────────────────────────────
    livekit_url: str = os.getenv("LIVEKIT_URL", "ws://127.0.0.1:7880")
    livekit_api_key: str = os.getenv("LIVEKIT_API_KEY", "")
    livekit_api_secret: str = os.getenv("LIVEKIT_API_SECRET", "")
    livekit_sip_uri: str = os.getenv("LIVEKIT_SIP_URI", "sip:agent@thinkkit-sip:5060")
    livekit_agent_name: str = os.getenv("LIVEKIT_AGENT_NAME", "thinklab-bengali-agent")
    deepgram_api_key: str = os.getenv("DEEPGRAM_API_KEY", "")
    deepgram_model: str = os.getenv("DEEPGRAM_MODEL", "nova-3")
    deepgram_language: str = os.getenv("DEEPGRAM_LANGUAGE", "bn")

    # ── Storage ───────────────────────────────────────────────────────────────
    database_path: str = os.getenv(
        "DATABASE_PATH", "storage/database/thinklab.db"
    )
    knowledge_base_path: str = os.getenv(
        "KNOWLEDGE_BASE_PATH",
        "thinklab_demo/data/thinklab_knowledge.json",
    )
    embedding_cache_path: str = os.getenv(
        "EMBEDDING_CACHE_PATH",
        "storage/embeddings/thinklab_embeddings.pt",
    )
    doctors_data_path: str = os.getenv(
        "DOCTORS_DATA_PATH", "thinklab_demo/data/doctors.json"
    )
    tests_data_path: str = os.getenv(
        "TESTS_DATA_PATH", "thinklab_demo/data/tests.json"
    )
    patients_data_path: str = os.getenv(
        "PATIENTS_DATA_PATH", "thinklab_demo/data/patient.json"
    )

    # ── Session / conversation ────────────────────────────────────────────────
    # Maximum conversation turns held in memory per call
    max_history_turns: int = int(os.getenv("MAX_HISTORY_TURNS", "40"))
    # Seconds of inactivity before a session is marked idle
    session_idle_timeout: int = int(os.getenv("SESSION_IDLE_TIMEOUT", "300"))

    # ── Scheduler (outbound reminder / follow-up calls) ──────────────────────
    scheduler_enabled: bool = (
        os.getenv("SCHEDULER_ENABLED", "false").lower() == "true"
    )
    reminder_hours_before: int = int(
        os.getenv("REMINDER_HOURS_BEFORE", "24")
    )
    # Timestamp-precise reminder engine (phone_call_service.py):
    reminder_minutes_before: int = int(
        os.getenv("REMINDER_MINUTES_BEFORE", "60")
    )
    reminder_poll_seconds: int = int(
        os.getenv("REMINDER_POLL_SECONDS", "60")
    )

    # ── Feature flags ─────────────────────────────────────────────────────────
    demo_mode: bool = os.getenv("DEMO_MODE", "true").lower() == "true"
    live_calls_enabled: bool = (
        os.getenv("LIVE_CALLS_ENABLED", "false").lower() == "true"
    )
    call_recording_enabled: bool = (
        os.getenv("CALL_RECORDING_ENABLED", "false").lower() == "true"
    )
    transcript_storage_enabled: bool = (
        os.getenv("TRANSCRIPT_STORAGE_ENABLED", "true").lower() == "true"
    )
    escalation_enabled: bool = (
        os.getenv("ESCALATION_ENABLED", "true").lower() == "true"
    )
    # Phone number to transfer escalated calls to
    escalation_phone: str = os.getenv("ESCALATION_PHONE", "")

    # ── Admin ─────────────────────────────────────────────────────────────────
    admin_api_key: str = os.getenv("ADMIN_API_KEY", "thinklab-demo-admin")
    test_patient_phone: str = os.getenv("TEST_PATIENT_PHONE", "")


settings = Settings()
