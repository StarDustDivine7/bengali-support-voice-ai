import json
import re


class PolicyRAG:
  """Simple keyword-based RAG retriever over the customer support policy KB."""

  def __init__(
      self, kb_path="amazon_india_customer_support_policy_kb_50mb_plus.json"
  ):
    with open(kb_path, "r", encoding="utf-8") as f:
      self.kb_data = json.load(f)

  def search(self, query, top_k=2):
    words = set(re.findall(r"\w+", query.lower()))
    scored = []
    for item in self.kb_data:
      text = item.get("text_en", "")
      if not text:
        continue
      score = len(words & set(re.findall(r"\w+", text.lower())))
      if score > 0:
        scored.append((score, text))
    scored.sort(reverse=True, key=lambda x: x[0])
    return "\n\n".join(text for _, text in scored[:top_k])
