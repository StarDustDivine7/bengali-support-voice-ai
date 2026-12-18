from __future__ import annotations

import os
import uuid
from bengali_normalizer import normalize_bengali_for_tts
from dotenv import load_dotenv
# pyrefly: ignore[missing-import]
from elevenlabs.client import ElevenLabs
# pyrefly: ignore[missing-import]
from elevenlabs.types import VoiceSettings

load_dotenv()

class ElevenLabsTTSEngine:
  """Human-like Bengali TTS engine using ElevenLabs."""

  def __init__(
      self,
      api_key: str | None = None,
      voice_id: str | None = None,
      model_id: str | None = None,
      output_dir: str = "audio_outputs",
  ):
    self.api_key = api_key or os.getenv("ELEVENLABS_API_KEY", "")
    self.voice_id = voice_id or os.getenv(
        "ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb"
    )
    self.model_id = model_id or os.getenv("ELEVENLABS_MODEL_ID", "eleven_v3")
    self.output_dir = output_dir
    os.makedirs(self.output_dir, exist_ok=True)
    self.client = ElevenLabs(api_key=self.api_key)

  def speak(
      self,
      text: str,
      output_path: str | None = None,
      voice_id: str | None = None,
  ) -> str:
    """Normalize Bengali text and synthesize natural speech to a unique MP3."""
    if not self.api_key:
      raise ValueError("ELEVENLABS_API_KEY is not set.")
    target_voice = voice_id or self.voice_id
    if not target_voice:
      raise ValueError("ELEVENLABS_VOICE_ID is not set.")

    normalized_text = normalize_bengali_for_tts(text)
    if not normalized_text:
      raise ValueError("Cannot synthesize empty text.")

    if output_path is None:
      output_path = os.path.join(
          self.output_dir, f"reply_{uuid.uuid4().hex[:10]}.mp3"
      )

    voice_settings = VoiceSettings(
        stability=0.5,
        similarity_boost=0.75,
    )

    try:
      audio_stream = self.client.text_to_speech.convert(
          voice_id=target_voice,
          text=normalized_text,
          model_id=self.model_id,
          language_code="bn",
          output_format="mp3_44100_128",
          voice_settings=voice_settings,
      )
      with open(output_path, "wb") as f:
        for chunk in audio_stream:
          if chunk:
            f.write(chunk)
    except Exception as exc:
      raise RuntimeError(f"ElevenLabs TTS synthesis failed: {exc}") from exc

    return output_path
