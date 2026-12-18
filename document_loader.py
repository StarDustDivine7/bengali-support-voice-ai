import json
import os
# pyrefly: ignore[missing-import]
from docx import Document
# pyrefly: ignore[missing-import]
from pypdf import PdfReader


def load_document_chunks(file_path: str, chunk_size: int = 500) -> list[str]:
  """Detect file type (.pdf, .docx, .txt, .json) and return text chunks."""
  ext = os.path.splitext(file_path)[1].lower()

  if ext == ".json":
    with open(file_path, "r", encoding="utf-8") as f:
      data = json.load(f)
    return [
        item.get("text_en", "").strip()
        for item in data
        if isinstance(item, dict) and item.get("text_en")
    ]

  if ext == ".pdf":
    reader = PdfReader(file_path)
    full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
  elif ext == ".docx":
    doc = Document(file_path)
    full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
  elif ext == ".txt":
    with open(file_path, "r", encoding="utf-8") as f:
      full_text = f.read()
  else:
    raise ValueError(f"Unsupported file type: {ext}")

  words = full_text.split()
  return [
      " ".join(words[i : i + chunk_size])
      for i in range(0, len(words), chunk_size)
      if words[i : i + chunk_size]
  ]