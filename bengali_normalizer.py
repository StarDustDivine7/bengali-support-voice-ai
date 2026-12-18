from __future__ import annotations

import re
import unicodedata

DEFAULT_PRONUNCIATION_DICT = {
    "OTP": "ওটিপি",
    "COD": "ক্যাশ অন ডেলিভারি",
    "UPI": "ইউপিআই",
    "EMI": "ইএমআই",
    "Refund": "রিফান্ড",
    "refund": "রিফান্ড",
    "Delivery": "ডেলিভারি",
    "delivery": "ডেলিভারি",
    "Order": "অর্ডার",
    "order": "অর্ডার",
    "Return": "রিটার্ন",
    "return": "রিটার্ন",
    "Cancel": "ক্যানসেল",
    "cancel": "ক্যানসেল",
    "Prime": "প্রাইম",
    "Policy": "পলিসি",
    "policy": "পলিসি",
    "Amazon": "অ্যামাজন",
    "পচনশীল দ্রব্য": "দ্রুত নষ্ট হয়ে যায় এমন জিনিস",
    "পচনশীল": "দ্রুত নষ্ট হয়ে যায় এমন",
}

BENGALI_DIGIT_MAP = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

BENGALI_NUM_WORDS = {
    0: "শূন্য",
    1: "এক",
    2: "দুই",
    3: "তিন",
    4: "চার",
    5: "পাঁচ",
    6: "ছয়",
    7: "সাত",
    8: "আট",
    9: "নয়",
    10: "দশ",
    11: "এগারো",
    12: "বারো",
    13: "তেরো",
    14: "চৌদ্দ",
    15: "পনেরো",
    16: "ষোলো",
    17: "সতেরো",
    18: "আঠারো",
    19: "উনিশ",
    20: "বিশ",
    24: "চব্বিশ",
    30: "ত্রিশ",
    48: "আটচল্লিশ",
    50: "পঞ্চাশ",
    60: "ষাট",
    72: "বাহাত্তর",
    100: "একশো",
    200: "দুশো",
    300: "তিনশো",
    400: "চারশো",
    500: "পাঁচশো",
    1000: "এক হাজার",
    2000: "দুই হাজার",
}

DIGIT_WORDS = {
    "0": "শূন্য",
    "1": "এক",
    "2": "দুই",
    "3": "তিন",
    "4": "চার",
    "5": "পাঁচ",
    "6": "ছয়",
    "7": "সাত",
    "8": "আট",
    "9": "নয়",
}


def _number_to_bengali_words(num_str: str) -> str:
  """Convert an integer string to natural Bengali words."""
  ascii_num = num_str.translate(BENGALI_DIGIT_MAP)
  if not ascii_num.isdigit():
    return num_str
  val = int(ascii_num)
  if val in BENGALI_NUM_WORDS:
    return BENGALI_NUM_WORDS[val]
  if 20 < val < 100:
    tens, ones = divmod(val, 10)
    return f"{BENGALI_NUM_WORDS.get(tens * 10, str(tens * 10))} {BENGALI_NUM_WORDS[ones]}"
  if 100 < val < 1000:
    hundreds, rem = divmod(val, 100)
    prefix = f"{BENGALI_NUM_WORDS[hundreds]}শো"
    return f"{prefix} {_number_to_bengali_words(str(rem))}" if rem else prefix
  return " ".join(DIGIT_WORDS[d] for d in ascii_num)


def normalize_bengali_for_tts(
    text: str, custom_dict: dict[str, str] | None = None
) -> str:
  """Normalize Bengali/mixed text for clear ElevenLabs TTS pronunciation."""
  if not text:
    return ""

  text = unicodedata.normalize("NFC", text)
  # Strip markdown symbols
  text = re.sub(r"[*_`~#>]+", " ", text)

  # Apply pronunciation dictionary (longest keys first)
  pron_dict = {**DEFAULT_PRONUNCIATION_DICT, **(custom_dict or {})}
  for src in sorted(pron_dict, key=len, reverse=True):
    pattern = (
        rf"\b{re.escape(src)}\b"
        if src.isascii()
        else re.escape(src)
    )
    text = re.sub(pattern, pron_dict[src], text)

  # Convert currency like ₹500, Rs. 500, INR 500 -> পাঁচশো টাকা
  def _replace_currency(match):
    return f"{_number_to_bengali_words(match.group(1))} টাকা"

  text = re.sub(
      r"(?:₹|Rs\.?|INR)\s*([0-9০-৯]+)",
      _replace_currency,
      text,
      flags=re.IGNORECASE,
  )

  # Convert standalone numbers to Bengali words
  text = re.sub(
      r"\b([0-9০-৯]+)\b",
      lambda m: _number_to_bengali_words(m.group(1)),
      text,
  )

  # Normalize punctuation and whitespace for natural pauses
  text = re.sub(r"\s*[-–—]\s*", ", ", text)
  text = re.sub(r"\s+", " ", text).strip()
  return text
