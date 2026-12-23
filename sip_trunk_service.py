"""
sip_trunk_service.py — SIP Trunk integration layer for ThinkLab.

Simple, proven pipeline (record → download → play):

  StasisStart → answer → personalised Bengali greeting (ElevenLabs WAV)
  → PlaybackFinished → ARI record (silence-terminated)
  → RecordingFinished → download WAV → ffmpeg 16kHz resample
  → Whisper STT (language=bn) → ConversationEngine (Gemini/Groq + LIS/RAG)
  → ElevenLabs reply WAV → ARI play → record again … until farewell/hangup.

Design rules that keep this stable:
  • No custom RTP sockets, bridges, or ExternalMedia — Asterisk owns media.
  • One turn in flight per channel: recording only starts after the previous
    reply finished playing, so nothing piles up.
  • Every event handler is exception-isolated; the ARI websocket auto-reconnects.
  • Startup seeds the DB and warms Gemini/ElevenLabs/intent classifier so no
    live call ever pays model-loading latency.

Supports local Asterisk + Linphone testing (SIP_TRUNK_MODE=asterisk_local)
and Airtel SIP trunk production (SIP_TRUNK_MODE=airtel_sip).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import tempfile
import time
from typing import Any

import httpx
import websockets

from config import settings
from conversation_engine import ConversationEngine
from session_manager import CallSession, session_manager

logger = logging.getLogger(__name__)


# ── Asterisk ARI client ───────────────────────────────────────────────────────

class AsteriskARIClient:
    """Thin Asterisk REST Interface (ARI) client for PJSIP trunk calls."""

    def __init__(self) -> None:
        self.base_url = settings.asterisk_ari_url.rstrip("/")
        self.app_name = settings.asterisk_ari_app
        self.mode = settings.sip_trunk_mode
        self.endpoint_name = settings.sip_trunk_endpoint
        self.from_number = settings.sip_trunk_from_number
        self._http = httpx.Client(
            auth=(settings.asterisk_ari_user, settings.asterisk_ari_password),
            timeout=15.0,
        )

    @property
    def configured(self) -> bool:
        return bool(self.base_url and settings.asterisk_ari_user and settings.asterisk_ari_password)

    def format_dial_target(self, destination: str) -> str:
        dest = (destination or "").strip()
        if self.mode == "airtel_sip":
            return f"PJSIP/{dest}@{self.endpoint_name}"
        if dest and dest != self.endpoint_name:
            return f"PJSIP/{dest}"
        return f"PJSIP/{self.endpoint_name}"

    def make_call(self, to_number: str, caller_id: str | None = None) -> dict[str, Any]:
        """Originate an outbound call through Asterisk ARI."""
        if not self.configured:
            raise RuntimeError("Asterisk ARI credentials are not configured.")
        endpoint = self.format_dial_target(to_number)
        resp = self._http.post(
            f"{self.base_url}/channels",
            params={
                "endpoint": endpoint,
                "app": self.app_name,
                "callerId": caller_id or self.from_number,
                "timeout": 30,
            },
        )
        resp.raise_for_status()
        data = resp.json()
        logger.info("SIP call originated mode=%s endpoint=%s channel_id=%s",
                    self.mode, endpoint, data.get("id"))
        return data

    def answer_channel(self, channel_id: str) -> None:
        self._http.post(f"{self.base_url}/channels/{channel_id}/answer").raise_for_status()

    def play_media(self, channel_id: str, media_uri: str) -> dict[str, Any]:
        """Play audio on a channel (e.g. 'sound:thinklab/<name>')."""
        resp = self._http.post(
            f"{self.base_url}/channels/{channel_id}/play",
            params={"media": media_uri},
        )
        resp.raise_for_status()
        return resp.json()

    def hangup_channel(self, channel_id: str) -> None:
        try:
            self._http.delete(f"{self.base_url}/channels/{channel_id}").raise_for_status()
        except Exception as exc:
            logger.warning("Hangup failed for channel %s: %s", channel_id, exc)

    def record_channel(self, channel_id: str, recording_name: str) -> dict[str, Any]:
        """Record caller speech until 3s of silence (max 25s).

        terminateOn='any' (silence or DTMF): this Asterisk build rejects
        terminateOn='silence' with "terminateOn invalid", and 'none' would
        force the full maxDuration on every turn.
        """
        resp = self._http.post(
            f"{self.base_url}/channels/{channel_id}/record",
            params={
                "name": recording_name,
                "format": "wav",
                "maxDurationSeconds": 25,
                "maxSilenceSeconds": 3,
                "ifExists": "overwrite",
                "beep": "false",
                "terminateOn": "any",
            },
        )
        resp.raise_for_status()
        return resp.json()

    def download_recording(self, recording_name: str) -> bytes:
        """Download a stored recording WAV from Asterisk ARI."""
        resp = self._http.get(f"{self.base_url}/recordings/stored/{recording_name}/file")
        resp.raise_for_status()
        return resp.content


_sip_client: AsteriskARIClient | None = None


def get_sip_client() -> AsteriskARIClient:
    """Return the singleton AsteriskARIClient."""
    global _sip_client
    if _sip_client is None:
        _sip_client = AsteriskARIClient()
    return _sip_client


# ── Conversation bridge ───────────────────────────────────────────────────────

class SIPConversationBridge:
    """Connects Asterisk ARI SIP calls to ThinkLab's ConversationEngine."""

    def __init__(
        self,
        engine: ConversationEngine,
        ari_client: AsteriskARIClient | None = None,
    ) -> None:
        self.engine = engine
        self.ari = ari_client or get_sip_client()

    def start_session(
        self,
        channel_id: str,
        caller_phone: str,
        direction: str = "inbound",
    ) -> CallSession:
        return session_manager.create(
            patient_phone=caller_phone,
            direction=direction,
            call_sid=channel_id,
        )

    def handle_turn(self, session: CallSession, user_text: str) -> str:
        """Run one ConversationEngine turn and return the Bengali reply."""
        return self.engine.reply(session, user_text)

    def end_session(self, session: CallSession) -> None:
        """Close the CallSession (with engine summary) and hang up the channel."""
        session_manager.close(session.call_id, engine=self.engine)
        self.ari.hangup_channel(session.call_sid or "")


# ── Audio helpers ──────────────────────────────────────────────────────────────

def _to_asterisk_wav(mp3_path: str) -> str:
    """Convert ElevenLabs MP3 to 8kHz mono PCM WAV for Asterisk playback."""
    wav_path = os.path.splitext(mp3_path)[0] + ".wav"
    result = subprocess.run(
        ["ffmpeg", "-y", "-i", mp3_path, "-ar", "8000", "-ac", "1", "-c:a", "pcm_s16le", wav_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    if result.returncode != 0 or not os.path.exists(wav_path):
        raise RuntimeError(
            "ffmpeg WAV conversion failed for %s: %s"
            % (mp3_path, result.stderr.decode(errors="replace")[-400:])
        )
    return os.path.splitext(os.path.basename(wav_path))[0]


def _resample_to_16k(raw_wav_path: str) -> str:
    """Resample Asterisk's 8kHz G.711 WAV to 16kHz mono PCM for Whisper."""
    out_path = raw_wav_path.replace(".wav", "_16k.wav")
    subprocess.run(
        ["ffmpeg", "-y", "-i", raw_wav_path,
         "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", out_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    return out_path


def _play_tts_reply(
    ari: AsteriskARIClient,
    tts: Any,
    channel_id: str,
    text: str,
    playback_to_channel: dict[str, str],
) -> str:
    """Synthesise Bengali text to a WAV and start playback on the channel.

    Retries once after a short delay: Docker Desktop's bind-mount propagation
    can lag between ffmpeg closing the file and Asterisk opening it.
    """
    mp3_path = tts.speak(text)
    sound_name = _to_asterisk_wav(mp3_path)
    for attempt in range(2):
        try:
            pb = ari.play_media(channel_id, f"sound:thinklab/{sound_name}")
            playback_to_channel[pb["id"]] = channel_id
            return text
        except Exception as exc:
            logger.warning("Playback attempt %d failed on %s (%s)",
                           attempt + 1, channel_id, exc)
            time.sleep(1.0)
    logger.error("Giving up playback on channel %s after retries", channel_id)
    return text


# ── Blocking per-event workers (run via asyncio.to_thread) ─────────────────────

def _on_stasis_start(
    ari: AsteriskARIClient,
    bridge: SIPConversationBridge,
    tts: Any,
    lis: Any,
    ch_id: str,
    caller: str,
    sessions: dict,
    playback_to_channel: dict,
    empty_turns: dict,
) -> None:
    ari.answer_channel(ch_id)
    session = bridge.start_session(ch_id, caller, direction="inbound")
    sessions[ch_id] = session
    empty_turns[ch_id] = 0

    greeting = (
        "নমস্কার। থিঙ্কল্যাব ডায়াগনস্টিক ল্যাবরেটরিতে আপনাকে স্বাগতম। "
        "আমি থিঙ্কি, আপনার এআই সহকারী। বলুন, কীভাবে সাহায্য করতে পারি?"
    )
    try:
        patient = lis.identify_patient(caller)
    except Exception as exc:
        logger.warning("Patient identification failed for %s: %s", caller, exc)
        patient = None
    if patient:
        session_manager.attach_patient(
            call_id=session.call_id,
            patient_id=patient["id"],
            name_bn=patient.get("name_bn") or patient.get("name", ""),
            address=patient.get("address", ""),
        )
        name = patient.get("name_bn") or patient.get("name", "")
        greeting = (
            f"নমস্কার {name}। থিঙ্কল্যাব ডায়াগনস্টিক ল্যাবরেটরিতে আপনাকে স্বাগতম। "
            f"আমি থিঙ্কি, আপনার এআই সহকারী। আজ কীভাবে সাহায্য করতে পারি?"
        )
    session.add_turn("assistant", greeting)
    logger.info("[%s] session=%s phone=%s — playing greeting", session.call_id, "inbound", caller)

    _play_tts_reply(ari, tts, ch_id, greeting, playback_to_channel)


def _on_recording_finished(
    ari: AsteriskARIClient,
    bridge: SIPConversationBridge,
    tts: Any,
    stt: Any,
    ch_id: str,
    rec_name: str,
    sessions: dict,
    playback_to_channel: dict,
    closing_channels: set,
    empty_turns: dict,
) -> None:
    """STT → ConversationEngine → TTS → play, or reprompt / hang up."""
    session = sessions[ch_id]

    user_text = ""
    try:
        wav_bytes = ari.download_recording(rec_name)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(wav_bytes)
            raw_path = tmp.name
        try:
            resampled = _resample_to_16k(raw_path)
            try:
                segments, _ = stt.transcribe(
                    resampled,
                    language="bn",
                    beam_size=5,
                    vad_filter=False,   # upstream silence-termination already bounds audio
                )
                user_text = " ".join(s.text.strip() for s in segments).strip()
            finally:
                os.unlink(resampled)
        finally:
            os.unlink(raw_path)
    except Exception as exc:
        logger.warning("STT pipeline failed on %s: %s", ch_id, exc)

    logger.info("[%s] STT result: %r", session.call_id, user_text[:120])

    if not user_text:
        # Never fabricate a user utterance — that caused the greeting loop.
        empty_turns[ch_id] = empty_turns.get(ch_id, 0) + 1
        if empty_turns[ch_id] >= 3:
            logger.warning("Channel %s: 3 silent turns — hanging up", ch_id)
            bridge.end_session(session)
            return
        _play_tts_reply(
            ari, tts, ch_id,
            "দুঃখিত, আপনার কথা শুনতে পাইনি। একটু কাছে এসে আবার বলুন।",
            playback_to_channel,
        )
        return

    empty_turns[ch_id] = 0
    reply_text = bridge.handle_turn(session, user_text)

    farewell_spoken = any(
        w in user_text.lower() for w in ("bye", "ধন্যবাদ", "রাখছি", "বিদায়")
    )
    if session.is_closed or session.is_escalated or farewell_spoken:
        closing_channels.add(ch_id)

    _play_tts_reply(ari, tts, ch_id, reply_text, playback_to_channel)


# ── ARI websocket session ──────────────────────────────────────────────────────

async def _run_ari_session(
    engine: ConversationEngine,
    tts: Any,
    lis: Any,
    stt: Any,
) -> None:
    ari = get_sip_client()
    bridge = SIPConversationBridge(engine=engine, ari_client=ari)

    ws_base = ari.base_url.replace("http://", "ws://").replace("https://", "wss://")
    ws_url = (
        f"{ws_base}/events?api_key={settings.asterisk_ari_user}:{settings.asterisk_ari_password}"
        f"&app={ari.app_name}"
    )

    sessions: dict[str, CallSession] = {}
    playback_to_channel: dict[str, str] = {}
    recording_to_channel: dict[str, str] = {}
    closing_channels: set[str] = set()
    empty_turns: dict[str, int] = {}

    def _channel_from_playback(event: dict) -> str | None:
        pb = event.get("playback", {}) or {}
        ch_id = playback_to_channel.pop(pb.get("id", ""), None)
        if ch_id:
            return ch_id
        target = pb.get("target_uri", "") or ""
        if target.startswith("channel:"):
            ch_id = target.split(":", 1)[1]
            if ch_id in sessions:
                return ch_id
        return None

    logger.info("Connecting to Asterisk ARI WebSocket: %s", ws_base)
    async with websockets.connect(ws_url) as ws:
        logger.info("ARI WebSocket connected (app=%s). Waiting for calls...", ari.app_name)
        async for raw in ws:
            try:
                event = json.loads(raw)
            except json.JSONDecodeError:
                continue
            etype = event.get("type")

            try:
                if etype == "StasisStart":
                    ch = event.get("channel", {})
                    ch_id = ch.get("id", "")
                    caller = ch.get("caller", {}).get("number", "unknown")
                    await asyncio.to_thread(
                        _on_stasis_start,
                        ari, bridge, tts, lis, ch_id, caller,
                        sessions, playback_to_channel, empty_turns,
                    )

                elif etype == "PlaybackFinished":
                    ch_id = _channel_from_playback(event)
                    if not ch_id or ch_id not in sessions:
                        continue
                    if ch_id in closing_channels:
                        bridge.end_session(sessions.pop(ch_id))
                        closing_channels.discard(ch_id)
                        empty_turns.pop(ch_id, None)
                        continue
                    rec_name = f"rec_{ch_id.replace('.', '_')}"
                    # Register the mapping BEFORE the HTTP call so a fast
                    # RecordingFinished event is never missed.
                    recording_to_channel[rec_name] = ch_id
                    try:
                        await asyncio.to_thread(ari.record_channel, ch_id, rec_name)
                    except httpx.HTTPStatusError as exc:
                        logger.warning("Record failed on channel %s: %s %s",
                                       ch_id, exc.response.status_code, exc.response.text)
                        recording_to_channel.pop(rec_name, None)

                elif etype in ("RecordingFinished", "RecordingFailed"):
                    rec = event.get("recording", {}) or {}
                    rec_name = rec.get("name", "")
                    ch_id = recording_to_channel.pop(rec_name, None)
                    if not ch_id or ch_id not in sessions:
                        continue
                    if etype == "RecordingFailed":
                        logger.warning("Recording failed on channel %s", ch_id)
                        empty_turns[ch_id] = empty_turns.get(ch_id, 0) + 1
                        await asyncio.to_thread(
                            _play_tts_reply, ari, tts, ch_id,
                            "দুঃখিত, আপনার কথা শুনতে পাইনি। আবার বলুন।",
                            playback_to_channel,
                        )
                        continue
                    await asyncio.to_thread(
                        _on_recording_finished,
                        ari, bridge, tts, stt, ch_id, rec_name,
                        sessions, playback_to_channel, closing_channels,
                        empty_turns,
                    )

                elif etype == "StasisEnd":
                    ch_id = event.get("channel", {}).get("id", "")
                    if ch_id in sessions:
                        session = sessions.pop(ch_id)
                        session_manager.close(session.call_id, engine=engine)
                    closing_channels.discard(ch_id)
                    empty_turns.pop(ch_id, None)

            except Exception as exc:
                # One bad event (TTS/ffmpeg/Gemini failure) must never kill
                # the websocket loop and strand live channels in Stasis.
                logger.exception("Unhandled ARI event error (%s): %s", etype, exc)


async def run_ari_loop() -> None:
    """Initialise all components (seed DB, warm clients), then serve forever."""
    from faster_whisper import WhisperModel
    from elevenlabs_tts import ElevenLabsTTSEngine
    from lis_service import LISService
    from rag_implement import PolicyRAG
    from intent_classifier import preload as preload_classifier
    import db
    import json as _json
    import threading

    logger.info("ThinkLab SIP agent starting …")

    # ── Database + seed data (same as the Twilio path) ──────────────────────
    db.init_db()
    for path, seed_fn in [
        (settings.doctors_data_path,   db.seed_doctors),
        (settings.tests_data_path,     db.seed_lab_tests),
        (settings.patients_data_path,  db.seed_patients),
    ]:
        try:
            with open(path, encoding="utf-8") as f:
                seed_fn(_json.load(f))
        except Exception as exc:
            logger.warning("Seed %s failed: %s", path, exc)

    # ── RAG / engine / services ─────────────────────────────────────────────
    logger.info("Loading knowledge base …")
    rag = PolicyRAG(
        kb_path=settings.knowledge_base_path,
        cache_path=settings.embedding_cache_path,
    )

    engine = ConversationEngine(rag=rag)
    tts = ElevenLabsTTSEngine()
    lis = LISService()

    # ── Warmups so no live call pays model-loading latency ──────────────────
    threading.Thread(target=preload_classifier, daemon=True, name="intent-preload").start()
    try:
        await asyncio.to_thread(engine.warmup)
        logger.info("LLM clients warmed (Gemini/Groq)")
    except Exception as exc:
        logger.warning("LLM warmup failed: %s", exc)
    try:
        await asyncio.to_thread(tts.warmup)
        logger.info("ElevenLabs warmup successful")
    except Exception as exc:
        logger.warning("ElevenLabs warmup failed: %s", exc)

    # ── Whisper STT ──────────────────────────────────────────────────────────
    logger.info("Loading Whisper STT model (%s) — this may take 10–30 s …",
                settings.whisper_model)
    stt = WhisperModel(
        settings.whisper_model,
        device=settings.whisper_device,
        compute_type=settings.whisper_compute_type,
    )
    logger.info("All components ready. Starting ARI loop …")

    while True:
        try:
            await _run_ari_session(engine, tts, lis, stt)
            logger.warning("ARI WebSocket closed normally — reconnecting in 3s")
        except Exception as exc:
            logger.error("ARI loop crashed (%s) — reconnecting in 3s", exc)
        await asyncio.sleep(3)


if __name__ == "__main__":
    import os as _os

    # Block HuggingFace hub traffic: `transformers` performs a synchronous
    # HTTPS check at import time that hangs when packets are silently dropped.
    # (run_sip_agent.sh also exports these before Python starts.)
    for _var, _val in {
        "TRANSFORMERS_OFFLINE":          "1",
        "HF_HUB_OFFLINE":                "1",
        "HF_DATASETS_OFFLINE":           "1",
        "HF_HUB_DISABLE_TELEMETRY":      "1",
        "DISABLE_TELEMETRY":             "1",
        "DO_NOT_TRACK":                  "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS":   "1",
        "TOKENIZERS_PARALLELISM":        "false",
    }.items():
        _os.environ[_var] = _val

    _fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    _sh = logging.StreamHandler()
    _sh.setFormatter(logging.Formatter(_fmt))
    _os.makedirs("logs", exist_ok=True)
    _fh = logging.FileHandler("logs/sip_agent.log", encoding="utf-8")
    _fh.setFormatter(logging.Formatter(_fmt))
    logging.root.setLevel(logging.INFO)
    logging.root.addHandler(_sh)
    logging.root.addHandler(_fh)

    asyncio.run(run_ari_loop())
