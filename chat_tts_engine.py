# import re
# import ChatTTS
# import numpy as np
# import soundfile as sf
# import torch
# import torchaudio


# class ChatTTSEngine:
#   """Human-like TTS engine using ChatTTS with speaker embedding."""
#   def __init__(self, ref_audio_path="National_Insurance_Welcome.mp3"):
#     self.chat = ChatTTS.Chat()
#     self.chat.load(compile=False)
#     self.spk_emb = self._load_speaker_embedding(ref_audio_path)

#   def _load_speaker_embedding(self, ref_audio_path):
#     """Sample a consistent ChatTTS speaker embedding string."""
#     torch.manual_seed(42)
#     return self.chat.sample_random_speaker()

#   def speak(self, text, output_path="reply.wav"):
#     """Synthesize natural, human-like speech and save to output_path."""
#     clean_text = re.sub(r"[^a-zA-Z0-9 .,!?]", " ", text).strip()
#     params_infer_code = ChatTTS.Chat.InferCodeParams(
#         spk_emb=self.spk_emb,
#         temperature=0.3,
#         top_P=0.7,
#         top_K=20,
#     )
#     params_refine_text = ChatTTS.Chat.RefineTextParams(
#         prompt="[oral_2][laugh_0][break_4]"
#     )
#     wavs = self.chat.infer(
#         [clean_text],
#         params_infer_code=params_infer_code,
#         params_refine_text=params_refine_text,
#     )
#     wav = wavs[0]
#     if hasattr(wav, "detach"):
#       wav = wav.detach().cpu().numpy()
#     audio = np.asarray(wav, dtype=np.float32).squeeze()
#     if audio.size == 0:
#       raise ValueError("ChatTTS generated empty audio")
#     sf.write(output_path, audio, 24000)
#     return output_path
