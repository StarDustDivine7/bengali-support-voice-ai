"""
bengali_normalizer.py — Bengali / mixed-language text normalisation for TTS.

normalize_bengali_for_tts(text) prepares text for natural-sounding ElevenLabs
Bengali synthesis by:
  1. Unicode NFC normalisation
  2. Markdown symbol stripping
  3. Pronunciation dictionary substitution (medical + general domain)
  4. Currency conversion  (₹500 → পাঁচশো টাকা)
  5. Standalone number → Bengali word conversion
  6. Punctuation normalisation for natural spoken pauses
  7. Whitespace collapse

Medical / lab domain additions cover:
  test names, body parts, clinical abbreviations, units, common instructions.
"""

from __future__ import annotations

import re
import unicodedata

# ── Pronunciation dictionary ──────────────────────────────────────────────────
# Keys are matched longest-first to avoid partial substitutions.
# Bengali script values are phonetically natural for ElevenLabs bn voice.

DEFAULT_PRONUNCIATION_DICT: dict[str, str] = {
    # ── Clinical abbreviations ────────────────────────────────────────────────
    "CBC":          "সম্পূর্ণ রক্ত গণনা",
    "FBS":          "ফাস্টিং ব্লাড সুগার",
    "HbA1c":        "এইচবিএওয়ানসি",
    "hba1c":        "এইচবিএওয়ানসি",
    "LFT":          "লিভার ফাংশন টেস্ট",
    "KFT":          "কিডনি ফাংশন টেস্ট",
    "TFT":          "থাইরয়েড ফাংশন টেস্ট",
    "TSH":          "থাইরয়েড স্টিমুলেটিং হরমোন",
    "ECG":          "ইসিজি",
    "RT-PCR":       "আরটি পিসিআর",
    "RTPCR":        "আরটি পিসিআর",
    "OPD":          "আউটডোর বিভাগ",
    "BP":           "রক্তচাপ",
    "RBC":          "লাল রক্তকণিকা",
    "WBC":          "শ্বেত রক্তকণিকা",
    "HDL":          "এইচডিএল",
    "LDL":          "এলডিএল",
    "ESR":          "ইএসআর",
    "CRP":          "সিআরপি",
    "PSA":          "পিএসএ",
    "HIV":          "এইচআইভি",
    "HBsAg":        "হেপাটাইটিস বি",
    "USG":          "আলট্রাসনোগ্রাফি",
    "MRI":          "এমআরআই",
    "CT":           "সিটি স্ক্যান",
    "X-ray":        "এক্স-রে",
    "INR":          "আইএনআর",
    "SGOT":         "এসজিওটি",
    "SGPT":         "এসজিপিটি",

    # ── Medical English words ─────────────────────────────────────────────────
    "appointment":          "অ্যাপয়েন্টমেন্ট",
    "Appointment":          "অ্যাপয়েন্টমেন্ট",
    "booking":              "বুকিং",
    "Booking":              "বুকিং",
    "report":               "রিপোর্ট",
    "Report":               "রিপোর্ট",
    "result":               "ফলাফল",
    "Result":               "ফলাফল",
    "test":                 "পরীক্ষা",
    "Test":                 "পরীক্ষা",
    "sample":               "নমুনা",
    "Sample":               "নমুনা",
    "collection":           "সংগ্রহ",
    "Collection":           "সংগ্রহ",
    "doctor":               "ডাক্তার",
    "Doctor":               "ডাক্তার",
    "Dr.":                  "ডাক্তার",
    "patient":              "রোগী",
    "Patient":              "রোগী",
    "fasting":              "উপবাস",
    "Fasting":              "উপবাস",
    "blood":                "রক্ত",
    "Blood":                "রক্ত",
    "urine":                "মূত্র",
    "Urine":                "মূত্র",
    "confirm":              "নিশ্চিত",
    "Confirm":              "নিশ্চিত",
    "cancel":               "বাতিল",
    "Cancel":               "বাতিল",
    "reschedule":           "পরিবর্তন",
    "Reschedule":           "পরিবর্তন",

    # ── Cardiology ────────────────────────────────────────────────────────────
    "Cardiology":           "হার্ট বিভাগ",
    "cardiology":           "হার্ট বিভাগ",
    "cardiologist":         "হার্ট বিশেষজ্ঞ",
    "Cardiologist":         "হার্ট বিশেষজ্ঞ",
    "cardiac":              "হার্টের",
    "Cardiac":              "হার্টের",
    "cholesterol":          "কোলেস্টেরল",
    "Cholesterol":          "কোলেস্টেরল",
    "triglyceride":         "ট্রাইগ্লিসারাইড",

    # ── Dermatology ───────────────────────────────────────────────────────────
    "Dermatology":          "চর্মরোগ বিভাগ",
    "dermatology":          "চর্মরোগ বিভাগ",
    "dermatologist":        "চর্মরোগ বিশেষজ্ঞ",
    "Dermatologist":        "চর্মরোগ বিশেষজ্ঞ",

    # ── Endocrinology ─────────────────────────────────────────────────────────
    "Endocrinology":        "হরমোন বিভাগ",
    "endocrinology":        "হরমোন বিভাগ",
    "endocrinologist":      "হরমোন বিশেষজ্ঞ",
    "diabetes":             "ডায়াবেটিস",
    "Diabetes":             "ডায়াবেটিস",
    "thyroid":              "থাইরয়েড",
    "Thyroid":              "থাইরয়েড",
    "insulin":              "ইনসুলিন",
    "Insulin":              "ইনসুলিন",

    # ── Neurology ─────────────────────────────────────────────────────────────
    "Neurology":            "স্নায়ুরোগ বিভাগ",
    "neurology":            "স্নায়ুরোগ বিভাগ",
    "neurologist":          "স্নায়ুরোগ বিশেষজ্ঞ",
    "migraine":             "মাইগ্রেন",
    "Migraine":             "মাইগ্রেন",

    # ── Gynaecology ───────────────────────────────────────────────────────────
    "Gynaecology":          "স্ত্রীরোগ বিভাগ",
    "gynaecology":          "স্ত্রীরোগ বিভাগ",
    "Gynecology":           "স্ত্রীরোগ বিভাগ",
    "gynecology":           "স্ত্রীরোগ বিভাগ",
    "gynaecologist":        "স্ত্রীরোগ বিশেষজ্ঞ",
    "pregnancy":            "গর্ভাবস্থা",

    # ── General medicine ──────────────────────────────────────────────────────
    "General Medicine":     "সাধারণ চিকিৎসা",
    "general medicine":     "সাধারণ চিকিৎসা",
    "Pathology":            "প্যাথলজি",
    "pathology":            "প্যাথলজি",
    "anaemia":              "রক্তশূন্যতা",
    "anemia":               "রক্তশূন্যতা",
    "Anaemia":              "রক্তশূন্যতা",
    "fever":                "জ্বর",
    "Fever":                "জ্বর",
    "dengue":               "ডেঙ্গু",
    "Dengue":               "ডেঙ্গু",
    "malaria":              "ম্যালেরিয়া",
    "Malaria":              "ম্যালেরিয়া",
    "infection":            "সংক্রমণ",
    "Infection":            "সংক্রমণ",
    "vitamin":              "ভিটামিন",
    "Vitamin":              "ভিটামিন",

    # ── Units ─────────────────────────────────────────────────────────────────
    "mg/dL":                "মিলিগ্রাম প্রতি ডেসিলিটার",
    "mmol/L":               "মিলিমোল প্রতি লিটার",
    "IU/L":                 "আইইউ প্রতি লিটার",
    "ng/mL":                "ন্যানোগ্রাম প্রতি মিলিলিটার",

    # ── General domain (preserved from original) ──────────────────────────────
    "OTP":                  "ওটিপি",
    "COD":                  "ক্যাশ অন ডেলিভারি",
    "UPI":                  "ইউপিআই",
    "EMI":                  "ইএমআই",
    "Refund":               "রিফান্ড",
    "refund":               "রিফান্ড",
    "Delivery":             "ডেলিভারি",
    "delivery":             "ডেলিভারি",
    "Order":                "অর্ডার",
    "order":                "অর্ডার",
    "Return":               "রিটার্ন",
    "return":               "রিটার্ন",
    "Prime":                "প্রাইম",
    "Policy":               "পলিসি",
    "policy":               "পলিসি",
    "Amazon":               "অ্যামাজন",
    "WhatsApp":             "হোয়াটসঅ্যাপ",
    "SMS":                  "এসএমএস",
    "AI":                   "এআই",

    # ── Difficult Bengali terms ───────────────────────────────────────────────
    "পচনশীল দ্রব্য":        "দ্রুত নষ্ট হয়ে যায় এমন জিনিস",
    "পচনশীল":               "দ্রুত নষ্ট হয়ে যায় এমন",
}

# ── Digit maps ────────────────────────────────────────────────────────────────

BENGALI_DIGIT_MAP = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

BENGALI_NUM_WORDS: dict[int, str] = {
    0: "শূন্য", 1: "এক", 2: "দুই", 3: "তিন", 4: "চার",
    5: "পাঁচ", 6: "ছয়", 7: "সাত", 8: "আট", 9: "নয়",
    10: "দশ", 11: "এগারো", 12: "বারো", 13: "তেরো", 14: "চৌদ্দ",
    15: "পনেরো", 16: "ষোলো", 17: "সতেরো", 18: "আঠারো", 19: "উনিশ",
    20: "বিশ", 21: "একুশ", 22: "বাইশ", 23: "তেইশ", 24: "চব্বিশ",
    25: "পঁচিশ", 26: "ছাব্বিশ", 27: "সাতাশ", 28: "আঠাশ", 29: "উনত্রিশ",
    30: "ত্রিশ", 40: "চল্লিশ", 48: "আটচল্লিশ", 50: "পঞ্চাশ",
    60: "ষাট", 70: "সত্তর", 72: "বাহাত্তর", 80: "আশি",
    90: "নব্বই", 100: "একশো", 200: "দুশো", 300: "তিনশো",
    400: "চারশো", 500: "পাঁচশো", 600: "ছয়শো", 700: "সাতশো",
    800: "আটশো", 900: "নয়শো", 1000: "এক হাজার", 2000: "দুই হাজার",
    5000: "পাঁচ হাজার", 10000: "দশ হাজার",
}

DIGIT_WORDS: dict[str, str] = {
    "0": "শূন্য", "1": "এক", "2": "দুই", "3": "তিন", "4": "চার",
    "5": "পাঁচ", "6": "ছয়", "7": "সাত", "8": "আট", "9": "নয়",
}

# Bengali tens (20–90)
_TENS = {
    2: "বিশ", 3: "ত্রিশ", 4: "চল্লিশ", 5: "পঞ্চাশ",
    6: "ষাট", 7: "সত্তর", 8: "আশি", 9: "নব্বই",
}

# ── Number → Bengali words ────────────────────────────────────────────────────

def _number_to_bengali_words(num_str: str) -> str:
    """Convert an integer string to natural Bengali words."""
    ascii_num = num_str.translate(BENGALI_DIGIT_MAP)
    if not ascii_num.isdigit():
        return num_str
    val = int(ascii_num)

    # Direct lookup
    if val in BENGALI_NUM_WORDS:
        return BENGALI_NUM_WORDS[val]

    # 21-99
    if 20 < val < 100:
        tens, ones = divmod(val, 10)
        tens_word = _TENS.get(tens, str(tens * 10))
        if ones == 0:
            return tens_word
        return f"{tens_word} {BENGALI_NUM_WORDS[ones]}"

    # 101-999
    if 100 < val < 1000:
        hundreds, rem = divmod(val, 100)
        h_word = BENGALI_NUM_WORDS.get(hundreds * 100)
        if not h_word:
            h_word = f"{BENGALI_NUM_WORDS[hundreds]}শো"
        if rem == 0:
            return h_word
        return f"{h_word} {_number_to_bengali_words(str(rem))}"

    # 1001-99999
    if 1000 < val < 100000:
        thousands, rem = divmod(val, 1000)
        t_word = f"{_number_to_bengali_words(str(thousands))} হাজার"
        if rem == 0:
            return t_word
        return f"{t_word} {_number_to_bengali_words(str(rem))}"

    # Fallback: digit-by-digit
    return " ".join(DIGIT_WORDS[d] for d in ascii_num if d in DIGIT_WORDS)


# ── Main normaliser ───────────────────────────────────────────────────────────

def normalize_bengali_for_tts(
    text: str,
    custom_dict: dict[str, str] | None = None,
) -> str:
    """
    Normalise Bengali / mixed-language text for natural ElevenLabs TTS.

    Steps:
      1. Unicode NFC
      2. Strip Markdown symbols
      3. Pronunciation dictionary (medical + general domain)
      4. Currency (₹500 → পাঁচশো টাকা)
      5. Percentage (50% → পঞ্চাশ শতাংশ)
      6. Standalone integers → Bengali words
      7. Punctuation → natural spoken pauses
      8. Whitespace collapse
    """
    if not text:
        return ""

    # 1. NFC normalise
    text = unicodedata.normalize("NFC", text)

    # 2. Strip Markdown
    text = re.sub(r"[*_`~#>|]+", " ", text)
    # Remove action directives if any leaked through
    text = re.sub(r"\[\[ACTION:.*?\]\]", "", text, flags=re.DOTALL)

    # 3. Pronunciation dictionary (longest keys first)
    pron_dict = {**DEFAULT_PRONUNCIATION_DICT, **(custom_dict or {})}
    for src in sorted(pron_dict, key=len, reverse=True):
        dst = pron_dict[src]
        if src.isascii():
            # Word-boundary match for ASCII tokens
            pattern = rf"(?<!\w){re.escape(src)}(?!\w)"
        else:
            pattern = re.escape(src)
        text = re.sub(pattern, dst, text)

    # 4. Currency  ₹500 / Rs. 500 / INR 500
    def _replace_currency(m: re.Match) -> str:
        return f"{_number_to_bengali_words(m.group(1))} টাকা"

    text = re.sub(
        r"(?:₹|Rs\.?)\s*([0-9০-৯,]+)",
        _replace_currency,
        text,
        flags=re.IGNORECASE,
    )

    # 5. Percentages  50% → পঞ্চাশ শতাংশ
    text = re.sub(
        r"\b([0-9০-৯]+)\s*%",
        lambda m: f"{_number_to_bengali_words(m.group(1))} শতাংশ",
        text,
    )

    # 6. Standalone integers (remove commas in numbers first: 1,500 → 1500)
    text = re.sub(r"(\d),(\d{3})", r"\1\2", text)
    text = re.sub(
        r"\b([0-9০-৯]+)\b",
        lambda m: _number_to_bengali_words(m.group(1)),
        text,
    )

    # 7. Punctuation → pauses
    text = re.sub(r"\s*[-–—]\s*", ", ", text)
    text = re.sub(r"[/\\]", " অথবা ", text)
    # Normalise multiple sentence-ending punctuation
    text = re.sub(r"[।.]{2,}", "।", text)
    text = re.sub(r"[!?]{2,}", "।", text)

    # 8. Whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text
