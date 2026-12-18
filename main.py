from deep_translator import MyMemoryTranslator
from elevenlabs_tts import ElevenLabsTTSEngine
from faster_whisper import WhisperModel
import gradio as gr
from rag_implement import PolicyRAG
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 1. Load models and clients once at startup
rag = PolicyRAG("amazon_india_customer_support_policy_kb_50mb_plus.json")
stt_model = WhisperModel("base", device="cpu", compute_type="int8")
tts_engine = ElevenLabsTTSEngine()
en_to_bn_translator = MyMemoryTranslator(source="en-IN", target="bn-IN")

model_id = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id, torch_dtype=torch.float16, device_map="auto"
)
model.eval()

BENGALI_TRANSLATION_FALLBACK = (
    "দুঃখিত, এই মুহূর্তে উত্তরটি বাংলায় তৈরি করতে সমস্যা হচ্ছে। অনুগ্রহ করে কিছুক্ষণ পর আবার চেষ্টা করুন।"
)


def _translate_to_english(text: str, detected_lang: str) -> str:
  """Translate non-English user query to English for accurate RAG retrieval."""
  if not text or detected_lang == "en":
    return text
  try:
    return MyMemoryTranslator(source=detected_lang, target="en-IN").translate(
        text[:450]
    )
  except Exception:
    return text


def _translate_to_bengali(eng_text: str) -> str:
  """Translate English policy answer to Bengali without ever returning English."""
  if not eng_text:
    return BENGALI_TRANSLATION_FALLBACK
  try:
    chunks = [eng_text[i : i + 400] for i in range(0, len(eng_text), 400)]
    translated = " ".join(en_to_bn_translator.translate(c) for c in chunks).strip()
    return translated or BENGALI_TRANSLATION_FALLBACK
  except Exception:
    return BENGALI_TRANSLATION_FALLBACK


def voice_bot(audio_path):
  if not audio_path:
    return "", None

  # Automatic language detection (supports Bengali, Hindi, English, etc.)
  segments, info = stt_model.transcribe(
      audio_path, beam_size=5, vad_filter=True
  )
  user_text = " ".join(s.text.strip() for s in segments).strip()
  detected_lang = getattr(info, "language", "en") or "en"

  search_query = _translate_to_english(user_text, detected_lang)
  context = rag.search(search_query)

  messages = [
      {
          "role": "system",
          "content": (
              "You are a helpful customer support agent. "
              "Answer concisely in 1 to 2 short sentences using ONLY this"
              f" policy:\n{context}\n\n"
              "Preserve all refund eligibility, amounts, and deadlines. "
              "Do not use markdown or bullet points."
          ),
      },
      {"role": "user", "content": search_query},
  ]
  prompt = tokenizer.apply_chat_template(
      messages, tokenize=False, add_generation_prompt=True
  )
  inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

  with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=80,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
    )
  eng_reply = tokenizer.decode(
      outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
  ).strip()

  bn_reply = _translate_to_bengali(eng_reply)

  try:
    out_audio = tts_engine.speak(bn_reply)
  except Exception as e:
    print("TTS Error:", e)
    out_audio = None

  return f"You ({detected_lang}): {user_text}\n\nBot (BN): {bn_reply}", out_audio


if __name__ == "__main__":
  gr.Interface(
      fn=voice_bot,
      inputs=gr.Audio(
          sources=["microphone"], type="filepath", label="Speak here"
      ),
      outputs=[
          gr.Textbox(label="Conversation"),
          gr.Audio(autoplay=True, label="Bengali Voice Reply"),
      ],
      title="Bengali Voice Assistant (RAG + ElevenLabs v3)",
  ).launch()
