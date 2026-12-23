"""
intent_classifier.py — Fast local intent classification using Qwen 2.5-0.5B.

The model is loaded lazily on first use, attaching the LoRA adapter from
outputs/checkpoint-500 when present (falls back to base Qwen otherwise).
Every call to classify() runs pure local inference (no network), keeping
voice latency low on CPU. Keyword rules run first; the LLM is only consulted
for utterances the keywords cannot classify.

Intents
───────
  book_appointment        — patient wants to book a new appointment
  cancel_appointment      — patient wants to cancel an existing appointment
  reschedule_appointment  — patient wants to change date/time of appointment
  query_appointment       — patient asks about their existing appointments
  query_test              — patient asks about lab tests (price, prep, etc.)
  query_report            — patient asks about report status / readiness
  book_home_collection    — patient wants home sample collection
  query_hours             — patient asks about lab timings / location
  query_payment           — patient asks about payment methods / fees
  emergency               — patient reports a medical emergency
  greeting                — opening pleasantry
  farewell                — closing the call
  affirmative             — yes / confirm / proceed
  negative                — no / cancel / stop
  unknown                 — none of the above

The classifier uses a zero-shot prompt: it lists the intents, presents the
utterance, and asks the model to respond with exactly one intent label.
If the model output is not a known label, it falls back to keyword rules.
"""

from __future__ import annotations

import logging
import re
import time
from functools import lru_cache
from typing import Literal

logger = logging.getLogger(__name__)

# ── Intent type ───────────────────────────────────────────────────────────────

IntentLabel = Literal[
    "book_appointment",
    "cancel_appointment",
    "reschedule_appointment",
    "query_appointment",
    "query_test",
    "query_report",
    "book_home_collection",
    "query_hours",
    "query_payment",
    "emergency",
    "greeting",
    "farewell",
    "affirmative",
    "negative",
    "unknown",
]

KNOWN_INTENTS: set[str] = {
    "book_appointment", "cancel_appointment", "reschedule_appointment",
    "query_appointment", "query_test", "query_report",
    "book_home_collection", "query_hours", "query_payment",
    "emergency", "greeting", "farewell", "affirmative", "negative", "unknown",
}

# ── Keyword fallback rules ────────────────────────────────────────────────────
# Evaluated in order; first match wins.

_KEYWORD_RULES: list[tuple[str, list[str]]] = [
    # Safety-critical — always first
    ("emergency", [
        "chest pain", "বুকে ব্যথা", "শ্বাস নিতে পারছি না", "unconscious",
        "অজ্ঞান", "emergency", "জরুরি অবস্থা", "stroke", "স্ট্রোক",
        "heart attack", "হার্ট অ্যাটাক", "severe pain", "তীব্র ব্যথা",
        "bleeding", "রক্তপাত",
    ]),
    # Specific multi-word phrases before single-word rules
    ("reschedule_appointment", [
        "reschedule", "পরিবর্তন করতে", "নতুন দিন", "নতুন সময়",
        "অন্য দিন", "তারিখ বদলাতে", "সময় বদলাতে",
    ]),
    ("cancel_appointment", [
        "অ্যাপয়েন্টমেন্ট বাতিল", "বুকিং বাতিল", "cancellation",
        "appointment cancel",
    ]),
    ("query_appointment", [
        "আমার অ্যাপয়েন্টমেন্ট", "আমার বুকিং", "appointment status",
        "my appointment", "কোন দিন আছে", "কখন আছে",
    ]),
    ("book_home_collection", [
        "home collection", "বাড়িতে রক্ত", "বাড়ি থেকে নমুনা",
        "বাড়িতে এসে", "home sample", "কেউ আসবে",
    ]),
    ("query_report", [
        "রিপোর্ট তৈরি", "রিপোর্ট হয়েছে", "রিপোর্ট পাবো",
        "result ready", "ফলাফল", "report status", "কবে পাবো",
        "রিপোর্ট", "report",
    ]),
    ("query_test", [
        "পরীক্ষার দাম", "কত টাকা লাগবে", "blood test", "রক্ত পরীক্ষা",
        "fasting", "উপবাস", "কতক্ষণ খালি পেট", "test price",
        "পরীক্ষা করাতে",
    ]),
    ("book_appointment", [
        "অ্যাপয়েন্টমেন্ট নিতে", "ডাক্তার দেখাতে চাই", "ডাক্তার দেখাবো",
        "appointment নিতে", "book appointment", "বুকিং করতে",
        "ডাক্তার দেখাতে", "দেখাতে চাই",
    ]),
    ("query_hours", [
        "কখন খোলা", "কখন বন্ধ", "ল্যাব কতক্ষণ", "opening time",
        "ঠিকানা", "কোথায় আছে", "location", "রবিবার খোলা",
    ]),
    ("query_payment", [
        "payment", "পেমেন্ট", "upi", "নগদ", "কীভাবে দেব",
        "কার্ডে", "online payment", "ফি কত", "insurance",
    ]),
    ("farewell", [
        "না, ধন্যবাদ", "আর কিছু নেই", "রাখছি", "বিদায়",
        "bye", "goodbye", "ধন্যবাদ", "thank you",
    ]),
    ("affirmative", [
        "হ্যাঁ করুন", "করে দিন", "নিশ্চিত করুন", "confirm",
        "হ্যাঁ", "ok", "okay", "sure", "ঠিক আছে",
    ]),
    ("negative", [
        "না করবেন না", "বাদ দিন", "দরকার নেই",
        "no", "না",
    ]),
    ("greeting", [
        "hello", "hi", "hey", "হ্যালো", "নমস্কার", "হাই", "সুপ্রভাত",
        "good morning", "good afternoon",
    ]),
]


def _keyword_classify(text: str) -> IntentLabel:
    t = text.lower()
    for intent, keywords in _KEYWORD_RULES:
        if any(kw in t for kw in keywords):
            return intent  # type: ignore[return-value]
    return "unknown"


# ── Model loading (lazy, once) ────────────────────────────────────────────────

_model = None
_tokenizer = None
_model_loaded = False


def _load_model() -> None:
    global _model, _tokenizer, _model_loaded
    if _model_loaded:
        return
    from config import settings

    if not settings.intent_classifier_enabled:
        logger.info("Intent classifier disabled in config — using keyword rules only")
        _model_loaded = True
        return

    try:
        import os
        import warnings

        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info("Loading Qwen intent classifier from %s …", settings.qwen_model_id)
        t0 = time.time()

        _tokenizer = AutoTokenizer.from_pretrained(
            settings.qwen_model_id,
            trust_remote_code=True,
        )

        # Suppress transformers' torch_dtype deprecation noise
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            base = AutoModelForCausalLM.from_pretrained(
                settings.qwen_model_id,
                dtype=torch.float32,
                device_map="cpu",
                trust_remote_code=True,
            )

        if os.path.exists(settings.qwen_adapter_path):
            try:
                _model = PeftModel.from_pretrained(base, settings.qwen_adapter_path)
                logger.info("LoRA adapter loaded from %s", settings.qwen_adapter_path)
            except Exception as peft_exc:
                _model = base
                logger.info(
                    "LoRA adapter skipped (%s) — using base Qwen", peft_exc
                )
        else:
            _model = base
            logger.info(
                "Using base Qwen for intent classification (no adapter at %s)",
                settings.qwen_adapter_path,
            )

        _model.eval()
        logger.info("Qwen intent classifier ready in %.1fs", time.time() - t0)
    except Exception as exc:
        logger.warning(
            "Could not load Qwen model (%s) — falling back to keyword rules", exc
        )
        _model = None
        _tokenizer = None
    _model_loaded = True


# ── Prompt template ───────────────────────────────────────────────────────────

_INTENT_LIST = ", ".join(sorted(KNOWN_INTENTS))

_PROMPT_TEMPLATE = """\
You are an intent classifier for a Bengali medical lab voice assistant.
Classify the following patient utterance into exactly one intent label.

Intent labels: {intents}

Rules:
- Respond with ONLY the intent label, nothing else.
- If the utterance is in Bengali, translate mentally then classify.
- Prefer the most specific intent.

Utterance: {utterance}
Intent:"""


def _llm_classify(text: str) -> IntentLabel | None:
    """Run Qwen inference. Returns None on failure."""
    if _model is None or _tokenizer is None:
        return None
    try:
        import torch

        prompt = _PROMPT_TEMPLATE.format(intents=_INTENT_LIST, utterance=text)
        inputs = _tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=512
        )
        with torch.no_grad():
            output_ids = _model.generate(
                **inputs,
                max_new_tokens=10,
                do_sample=False,
                pad_token_id=_tokenizer.eos_token_id,
            )
        generated = output_ids[0][inputs["input_ids"].shape[1]:]
        raw = _tokenizer.decode(generated, skip_special_tokens=True).strip().lower()
        # Extract first word
        label = re.split(r"[\s,.\n]", raw)[0]
        if label in KNOWN_INTENTS:
            return label  # type: ignore[return-value]
    except Exception as exc:
        logger.debug("LLM classify error: %s", exc)
    return None


# ── Public API ────────────────────────────────────────────────────────────────

def classify(text: str) -> IntentLabel:
    """
    Classify patient utterance into an IntentLabel.

    Strategy:
      1. Emergency keywords — always checked first (safety-critical).
      2. Keyword rules — fast, deterministic, language-aware.
      3. Qwen LLM inference — only when keyword rules return 'unknown'.
    """
    if not text or not text.strip():
        return "unknown"

    # Always check emergency first regardless of model
    t = text.lower()
    for _, keywords in _KEYWORD_RULES[:1]:  # first rule is emergency
        for kw in keywords:
            if kw in t:
                return "emergency"

    # Keyword rules first (faster and more reliable for Bengali)
    kw_result = _keyword_classify(text)
    if kw_result != "unknown":
        logger.debug("KW intent: %s for '%s'", kw_result, text[:60])
        return kw_result

    # Only call LLM when keywords couldn't classify
    if not _model_loaded:
        _load_model()

    llm_result = _llm_classify(text)
    if llm_result and llm_result != "unknown":
        logger.debug("LLM intent: %s for '%s'", llm_result, text[:60])
        return llm_result

    return "unknown"


def classify_with_confidence(text: str) -> tuple[IntentLabel, str]:
    """
    Returns (intent, source) where source is 'llm' or 'keyword'.
    Useful for logging and debugging.
    """
    if not text or not text.strip():
        return "unknown", "keyword"

    t = text.lower()
    for kw in dict(_KEYWORD_RULES)["emergency"]:
        if kw in t:
            return "emergency", "keyword"

    if not _model_loaded:
        _load_model()

    llm_result = _llm_classify(text)
    if llm_result:
        return llm_result, "llm"

    return _keyword_classify(text), "keyword"


def preload() -> None:
    """Call at app startup to warm up the model before the first call arrives."""
    _load_model()
