# pyrefly: ignore[missing-import]
from deep_translator import MyMemoryTranslator
from elevenlabs_tts import ElevenLabsTTSEngine
from faster_whisper import WhisperModel
# pyrefly: ignore[missing-import]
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


def voice_bot(audio_path, history=None):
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

  print(f"User ({detected_lang}): {user_text}")
  messages = [
      {
          "role": "system",
          "content": (
              "You are a helpful customer support agent. "
              "Answer concisely in 1 to 2 short sentences using ONLY this"
              f" policy:\n{context}\n\n"
              "If the user's question is too vague or broad, ask a short"
              " clarifying question (for example, which product category or"
              " policy topic they mean) instead of guessing. "
              "Preserve all refund eligibility, amounts, and deadlines. "
              "Do not use markdown or bullet points."
          ),
      },
  ]
  for prev_user, prev_bot in (history or [])[-2:]:
    messages.append({"role": "user", "content": prev_user})
    messages.append({"role": "assistant", "content": prev_bot})
  messages.append({"role": "user", "content": search_query})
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
  print(f"Bot (EN): {eng_reply}")
  print(f"Bot (BN): {bn_reply}")
  try:
    out_audio = tts_engine.speak(bn_reply)
  except Exception as e:
    print("TTS Error:", e)
    out_audio = None

  return f"You ({detected_lang}): {user_text}\n\nBot (BN): {bn_reply}", out_audio


def load_kb(file_obj):
  global rag
  if file_obj is None:
    return "No file selected."
  rag = PolicyRAG(kb_path=file_obj.name, cache_path="custom_kb_embeddings.pt")
  return f"Loaded: {file_obj.name} ({len(rag.texts)} chunks)"


def voice_chat(audio_path, history):
  history = history or []
  if not audio_path:
    return history, None

  reply_display, out_audio = voice_bot(audio_path, history)
  if "Bot (BN):" in reply_display:
    user_part, bot_part = reply_display.split("\n\nBot (BN): ", 1)
    user_part = user_part.split(": ", 1)[-1]
    history.append((user_part, bot_part))
  return history, out_audio


if __name__ == "__main__":
  
  with gr.Blocks(title="Bengali Voice Assistant") as demo:
    gr.Markdown("## Bengali Voice Assistant")

    with gr.Row():
      kb_file = gr.File(
          label="Upload Knowledge Base (.pdf, .docx, .txt, .json)",
          file_types=[".pdf", ".docx", ".txt", ".json"],
      )
      kb_status = gr.Textbox(
          label="Knowledge Base Status",
          value="Default: amazon_india_customer_support_policy_kb_50mb_plus.json",
          interactive=False,
      )

    kb_file.change(fn=load_kb, inputs=kb_file, outputs=kb_status)

    chatbot = gr.Chatbot(label="Conversation History")
    mic_input = gr.Audio(
        sources=["microphone"], type="filepath", label="Speak here"
    )
    audio_output = gr.Audio(autoplay=True, label="Bengali Voice Reply")

    mic_input.stop_recording(
        fn=voice_chat,
        inputs=[mic_input, chatbot],
        outputs=[chatbot, audio_output],
    )

  demo.launch()
