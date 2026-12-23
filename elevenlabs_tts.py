"""
elevenlabs_tts.py — ElevenLabs Bengali TTS engine.

Two synthesis modes
───────────────────
  speak(text) → str
      Normalises text, synthesises MP3, writes to audio_outputs/, returns path.
      Used by the Gradio demo.

  speak_to_bytes(text) → bytes
      Normalises text, synthesises, returns raw MP3 bytes.
      Used by the telephony layer (streams audio over HTTP).

  speak_streamed(text) → Iterator[bytes]
      Yields raw audio chunks as they arrive from the ElevenLabs API.
      Used for ultra-low-latency streaming to telephony.
"""

from __future__ import annotations

import logging
import os
import uuid
from typing import Iterator

from bengali_normalizer import normalize_bengali_for_tts
from config import settings
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# ── Lazy client ───────────────────────────────────────────────────────────────

_client = None


def _get_client():
    global _client
    if _client is not None:
        return _client
    try:
        from elevenlabs.client import ElevenLabs
        _client = ElevenLabs(api_key=settings.elevenlabs_api_key)
        logger.info(
            "ElevenLabs client initialised (voice=%s model=%s)",
            settings.elevenlabs_voice_id,
            settings.elevenlabs_model_id,
        )
    except ImportError as exc:
        # Surface a clear install message, then re-raise
        missing = str(exc)
        logger.error("ElevenLabs missing dependency — %s", missing)
        raise RuntimeError(
            f"ElevenLabs dependency missing: {missing}. "
            "Run: pip install websockets"
        ) from exc
    except Exception as exc:
        logger.error("ElevenLabs client init failed: %s", exc)
        raise
    return _client


def _build_voice_settings():
    from elevenlabs.types import VoiceSettings
    return VoiceSettings(
        stability=settings.elevenlabs_stability,
        similarity_boost=settings.elevenlabs_similarity_boost,
        style=0.0,
        use_speaker_boost=True,
    )


# Models that accept an explicit language_code (Bengali tag "bn").
# Flash models reject it and rely on automatic language detection instead.
_EXPLICIT_LANGUAGE_MODELS = {"eleven_v3", "eleven_multilingual_v2"}


def _model_accepts_language_code(model_id: str) -> bool:
    return (model_id or "").strip().lower() in _EXPLICIT_LANGUAGE_MODELS


# ── Core synthesis helper ─────────────────────────────────────────────────────

def _synthesise_stream(
    text: str,
    voice_id: str | None = None,
) -> Iterator[bytes]:
    """
    Call ElevenLabs API and yield audio byte chunks.
    Raises ValueError for missing config, RuntimeError on API failure.
    """
    api_key = settings.elevenlabs_api_key
    target_voice = voice_id or settings.elevenlabs_voice_id

    if not api_key:
        raise ValueError(
            "ELEVENLABS_API_KEY is not set. Add it to your .env file."
        )
    if not target_voice:
        raise ValueError(
            "ELEVENLABS_VOICE_ID is not set. Add it to your .env file."
        )

    normalised = normalize_bengali_for_tts(text)
    if not normalised:
        raise ValueError("Cannot synthesise empty text after normalisation.")

    client = _get_client()
    try:
        request = dict(
            voice_id=target_voice,
            text=normalised,
            model_id=settings.elevenlabs_model_id,
            output_format="mp3_44100_128",
            voice_settings=_build_voice_settings(),
        )
        if _model_accepts_language_code(settings.elevenlabs_model_id):
            request["language_code"] = "bn"
        stream = client.text_to_speech.convert(**request)
        for chunk in stream:
            if chunk:
                yield chunk
    except Exception as exc:
        raise RuntimeError(f"ElevenLabs TTS synthesis failed: {exc}") from exc


# ── Public API ────────────────────────────────────────────────────────────────

class ElevenLabsTTSEngine:
    """
    Bengali TTS engine backed by ElevenLabs.
    Stateless — safe to share across threads.
    """

    def __init__(
        self,
        api_key: str | None = None,
        voice_id: str | None = None,
        model_id: str | None = None,
        output_dir: str | None = None,
    ):
        # Allow per-instance overrides; defaults come from settings
        if api_key:
            settings.elevenlabs_api_key = api_key
        if voice_id:
            settings.elevenlabs_voice_id = voice_id
        if model_id:
            settings.elevenlabs_model_id = model_id
        self.output_dir = output_dir or settings.tts_output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    # ── File-based (Gradio / local demo) ──────────────────────────────────────

    def speak(
        self,
        text: str,
        output_path: str | None = None,
        voice_id: str | None = None,
    ) -> str:
        """
        Synthesise Bengali speech and write to an MP3 file.
        Returns the absolute output file path.
        """
        if output_path is None:
            output_path = os.path.join(
                self.output_dir, f"reply_{uuid.uuid4().hex[:10]}.mp3"
            )

        with open(output_path, "wb") as f:
            for chunk in _synthesise_stream(text, voice_id):
                f.write(chunk)

        logger.debug("TTS wrote %d bytes to %s", os.path.getsize(output_path), output_path)
        return output_path

    # ── Bytes-based (telephony / HTTP streaming) ───────────────────────────────

    def speak_to_bytes(
        self,
        text: str,
        voice_id: str | None = None,
    ) -> bytes:
        """
        Synthesise Bengali speech and return raw MP3 bytes.
        Use this when you need to send audio over HTTP (e.g. telephony play URL).
        """
        buf = bytearray()
        for chunk in _synthesise_stream(text, voice_id):
            buf.extend(chunk)
        logger.debug("TTS generated %d bytes (in-memory)", len(buf))
        return bytes(buf)

    def speak_streamed(
        self,
        text: str,
        voice_id: str | None = None,
    ) -> Iterator[bytes]:
        """
        Yield raw MP3 audio chunks as they arrive from ElevenLabs.
        Use this for lowest-latency streaming to telephony endpoints.
        """
        yield from _synthesise_stream(text, voice_id)

    # ── Utility ───────────────────────────────────────────────────────────────

    def normalise_only(self, text: str) -> str:
        """Return normalised Bengali text without synthesising (for testing)."""
        return normalize_bengali_for_tts(text)

    def warmup(self) -> bool:
        """
        Synthesise a silent short phrase to pre-establish the ElevenLabs
        connection. Returns True on success, False on failure.
        Call once at app startup to eliminate cold-start latency on first call.
        """
        try:
            _ = self.speak_to_bytes("নমস্কার।")
            logger.info("ElevenLabs TTS warmup successful")
            return True
        except Exception as exc:
            logger.warning("ElevenLabs TTS warmup failed: %s", exc)
            return False


# ── Module-level convenience functions ───────────────────────────────────────

_default_engine: ElevenLabsTTSEngine | None = None


def get_tts_engine() -> ElevenLabsTTSEngine:
    """Return the module-level shared TTS engine instance."""
    global _default_engine
    if _default_engine is None:
        _default_engine = ElevenLabsTTSEngine()
    return _default_engine


def synthesise_to_file(text: str, output_path: str | None = None) -> str:
    """Convenience wrapper: synthesise text → MP3 file, return path."""
    return get_tts_engine().speak(text, output_path)


def synthesise_to_bytes(text: str) -> bytes:
    """Convenience wrapper: synthesise text → raw MP3 bytes."""
    return get_tts_engine().speak_to_bytes(text)
