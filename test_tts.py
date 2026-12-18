# from concurrent.futures import ThreadPoolExecutor
# import os
# from bengali_normalizer import normalize_bengali_for_tts
# from elevenlabs_tts import ElevenLabsTTSEngine

# TEST_SENTENCES = [
#     "নমস্কার, আপনার অর্ডার নিয়ে কী সমস্যা হচ্ছে?",
#     "পচনশীল দ্রব্যের ক্ষেত্রে রিফান্ডের আলাদা নিয়ম রয়েছে।",
#     "আপনার অর্ডার আগামী তিন দিনের মধ্যে পৌঁছে যাবে।",
#     "আপনার মোবাইলে একটি ওটিপি পাঠানো হয়েছে।",
#     "আপনার পাঁচশো টাকা রিফান্ড করা হবে।",
# ]


# def test_normalizer():
#   assert "ওটিপি" in normalize_bengali_for_tts("আপনার OTP পাঠানো হয়েছে।")
#   assert "রিফান্ড" in normalize_bengali_for_tts("আপনার Refund করা হবে।")
#   assert "ডেলিভারি" in normalize_bengali_for_tts("Delivery আগামীকাল হবে।")
#   assert "দ্রুত নষ্ট হয়ে যায় এমন জিনিস" in normalize_bengali_for_tts(
#       "পচনশীল দ্রব্যের ক্ষেত্রে নিয়ম আলাদা।"
#   )
#   assert "পাঁচশো টাকা" in normalize_bengali_for_tts("আপনার ₹500 রিফান্ড হবে।")
#   print("Normalizer tests passed.")


# def test_tts_synthesis():
#   engine = ElevenLabsTTSEngine(output_dir="audio_outputs/test")
#   if not engine.api_key or engine.api_key == "your_api_key_here":
#     print(
#         "Skipping live ElevenLabs API audio generation: ELEVENLABS_API_KEY is"
#         " not configured."
#     )
#     return

#   def _synth(sentence):
#     path = engine.speak(sentence)
#     assert os.path.exists(path) and os.path.getsize(path) > 0
#     return path

#   with ThreadPoolExecutor(max_workers=2) as pool:
#     paths = list(pool.map(_synth, TEST_SENTENCES))

#   assert len(set(paths)) == len(TEST_SENTENCES), "Audio filenames must be unique"
#   print(f"Generated {len(paths)} unique Bengali audio files:")
#   for p in paths:
#     print(" -", p)


# if __name__ == "__main__":
#   test_normalizer()
#   test_tts_synthesis()
