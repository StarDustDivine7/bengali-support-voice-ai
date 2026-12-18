import os
from document_loader import load_document_chunks
from sentence_transformers import SentenceTransformer, util
import torch


class PolicyRAG:
  """Semantic RAG retriever using sentence-transformers with cached embeddings."""

  def __init__(
      self,
      kb_path="amazon_india_customer_support_policy_kb_50mb_plus.json",
      cache_path="kb_embeddings.pt",
      model_name="all-MiniLM-L6-v2",
  ):
    self.texts = load_document_chunks(kb_path)
    self.embedder = SentenceTransformer(model_name)

    if os.path.exists(cache_path):
      self.embeddings = torch.load(cache_path, map_location="cpu")
    else:
      self.embeddings = self.embedder.encode(
          self.texts,
          convert_to_tensor=True,
          show_progress_bar=True,
          batch_size=64,
      )
      torch.save(self.embeddings.cpu(), cache_path)

  def search(self, query: str, top_k: int = 2) -> str:
    if not query or not self.texts:
      return ""
    query_emb = self.embedder.encode(query, convert_to_tensor=True).cpu()
    scores = util.cos_sim(query_emb, self.embeddings.cpu())[0]
    top_indices = torch.topk(scores, k=min(top_k, len(self.texts))).indices.tolist()
    return "\n\n".join(self.texts[i] for i in top_indices)








# import json
# import re


# class PolicyRAG:
#   """Simple keyword-based RAG retriever over the customer support policy KB."""

#   def __init__(
#       self, kb_path="amazon_india_customer_support_policy_kb_50mb_plus.json"
#   ):
#     with open(kb_path, "r", encoding="utf-8") as f:
#       self.kb_data = json.load(f)

#   def search(self, query, top_k=2):
#     words = set(re.findall(r"\w+", query.lower()))
#     scored = []
#     for item in self.kb_data:
#       text = item.get("text_en", "")
#       if not text:
#         continue
#       score = len(words & set(re.findall(r"\w+", text.lower())))
#       if score > 0:
#         scored.append((score, text))
#     scored.sort(reverse=True, key=lambda x: x[0])
#     return "\n\n".join(text for _, text in scored[:top_k])
