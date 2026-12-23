"""
rag_implement.py — Semantic RAG retriever using sentence-transformers.

PolicyRAG
─────────
  __init__(kb_path, cache_path, model_name)
      Loads the knowledge base, encodes it (or loads cached embeddings),
      and stores everything in memory.

  search(query, top_k, min_score) → str
      Encodes the query, computes cosine similarities, returns the top-k
      chunks above min_score joined by double newlines.

  reload(kb_path)
      Hot-reload the knowledge base and rebuild embeddings.
      Call this when knowledge base JSON is updated without restarting.

Embedding model: all-MiniLM-L6-v2  (~80 MB, runs on CPU in <50 ms/query).
Cache: embeddings are saved to storage/embeddings/thinklab_embeddings.pt
       and reloaded on startup; rebuilt automatically if the cache is absent
       or if the number of KB entries has changed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time

import torch
from sentence_transformers import SentenceTransformer, util

from document_loader import load_document_chunks

logger = logging.getLogger(__name__)

_DEFAULT_KB   = "thinklab_demo/data/thinklab_knowledge.json"
_DEFAULT_CACHE = "storage/embeddings/thinklab_embeddings.pt"
_DEFAULT_MODEL = "all-MiniLM-L6-v2"


def _kb_fingerprint(kb_path: str) -> str:
    """SHA-256 of the raw KB file — used to detect KB changes."""
    try:
        with open(kb_path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:16]
    except OSError:
        return ""


class PolicyRAG:
    """
    Semantic retrieval-augmented generation over the ThinkLab knowledge base.
    Thread-safe for concurrent reads; not safe for concurrent reloads.
    """

    def __init__(
        self,
        kb_path: str = _DEFAULT_KB,
        cache_path: str = _DEFAULT_CACHE,
        model_name: str = _DEFAULT_MODEL,
    ) -> None:
        self.kb_path = kb_path
        self.cache_path = cache_path
        self.model_name = model_name

        self.texts: list[str] = []
        self.embeddings: torch.Tensor | None = None
        self._fingerprint: str = ""

        # Load model
        self.embedder = self._load_embedder(model_name)

        # Load KB + embeddings
        self._load_kb_and_embeddings()

    # ── Model loading ──────────────────────────────────────────────────────────

    @staticmethod
    def _load_embedder(model_name: str) -> SentenceTransformer:
        t0 = time.time()
        try:
            embedder = SentenceTransformer(model_name, local_files_only=True)
            logger.info("Embedder loaded from local cache in %.1fs", time.time() - t0)
        except Exception:
            logger.info("Downloading embedder %s …", model_name)
            embedder = SentenceTransformer(model_name)
            logger.info("Embedder downloaded in %.1fs", time.time() - t0)
        return embedder

    # ── KB + embedding loading ────────────────────────────────────────────────

    def _load_kb_and_embeddings(self) -> None:
        """Load KB texts and embeddings. Build cache if missing or stale."""
        self.texts = load_document_chunks(self.kb_path)
        if not self.texts:
            logger.warning("Knowledge base is empty: %s", self.kb_path)
            self.embeddings = torch.zeros((0, 384))
            return

        current_fp = _kb_fingerprint(self.kb_path)

        # Try to load cached embeddings
        cache_valid = False
        if os.path.exists(self.cache_path):
            try:
                cached = torch.load(self.cache_path, map_location="cpu", weights_only=False)
                # Cache format: tensor directly, or dict with fingerprint
                if isinstance(cached, dict):
                    if (
                        cached.get("fingerprint") == current_fp
                        and cached.get("n_chunks") == len(self.texts)
                    ):
                        self.embeddings = cached["embeddings"]
                        cache_valid = True
                        logger.info(
                            "Loaded %d embeddings from cache (fp=%s)",
                            len(self.texts), current_fp,
                        )
                else:
                    # Legacy format: bare tensor — accept if size matches
                    if cached.shape[0] == len(self.texts):
                        self.embeddings = cached
                        cache_valid = True
                        logger.info(
                            "Loaded %d embeddings from legacy cache",
                            len(self.texts),
                        )
            except Exception as exc:
                logger.warning("Could not load embedding cache (%s), rebuilding …", exc)

        if not cache_valid:
            self._build_and_save_embeddings(current_fp)

        self._fingerprint = current_fp

    def _build_and_save_embeddings(self, fingerprint: str = "") -> None:
        """Encode all KB chunks and persist to disk."""
        logger.info(
            "Building embeddings for %d KB chunks …", len(self.texts)
        )
        t0 = time.time()
        self.embeddings = self.embedder.encode(
            self.texts,
            convert_to_tensor=True,
            show_progress_bar=False,
            batch_size=64,
        ).cpu()
        logger.info(
            "Embeddings built in %.1fs (%d×%d)",
            time.time() - t0,
            self.embeddings.shape[0],
            self.embeddings.shape[1],
        )

        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        torch.save(
            {
                "embeddings": self.embeddings,
                "fingerprint": fingerprint,
                "n_chunks": len(self.texts),
            },
            self.cache_path,
        )
        logger.info("Embeddings saved to %s", self.cache_path)

    # ── Search ────────────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.35,
    ) -> str:
        """
        Retrieve the most relevant KB chunks for `query`.
        Returns chunks joined by double newlines, or "" if none pass threshold.
        """
        if not query or not self.texts or self.embeddings is None:
            return ""

        t0 = time.time()
        query_emb = self.embedder.encode(
            query, convert_to_tensor=True
        ).cpu()
        scores = util.cos_sim(query_emb, self.embeddings)[0]
        top = torch.topk(scores, k=min(top_k, len(self.texts)))

        results = [
            self.texts[int(idx)]
            for score, idx in zip(
                top.values.tolist(), top.indices.tolist()
            )
            if float(score) >= min_score
        ]

        logger.debug(
            "RAG search '%.50s' → %d results in %.0fms",
            query, len(results), (time.time() - t0) * 1000,
        )
        return "\n\n".join(results)

    def search_with_scores(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.35,
    ) -> list[tuple[str, float]]:
        """
        Like search() but returns (chunk_text, score) tuples.
        Useful for debugging retrieval quality.
        """
        if not query or not self.texts or self.embeddings is None:
            return []

        query_emb = self.embedder.encode(
            query, convert_to_tensor=True
        ).cpu()
        scores = util.cos_sim(query_emb, self.embeddings)[0]
        top = torch.topk(scores, k=min(top_k, len(self.texts)))

        return [
            (self.texts[int(idx)], float(score))
            for score, idx in zip(
                top.values.tolist(), top.indices.tolist()
            )
            if float(score) >= min_score
        ]

    # ── Hot-reload ────────────────────────────────────────────────────────────

    def reload(self, kb_path: str | None = None) -> None:
        """
        Reload the knowledge base and rebuild embeddings.
        Safe to call at runtime; updates are atomic from the caller's perspective.
        """
        if kb_path:
            self.kb_path = kb_path
        logger.info("Hot-reloading knowledge base from %s", self.kb_path)
        self.texts = load_document_chunks(self.kb_path)
        new_fp = _kb_fingerprint(self.kb_path)
        self._build_and_save_embeddings(new_fp)
        self._fingerprint = new_fp
        logger.info("Knowledge base reloaded (%d chunks)", len(self.texts))

    # ── Info ──────────────────────────────────────────────────────────────────

    def info(self) -> dict:
        return {
            "kb_path": self.kb_path,
            "n_chunks": len(self.texts),
            "embedding_dim": (
                self.embeddings.shape[1]
                if self.embeddings is not None and len(self.embeddings.shape) > 1
                else 0
            ),
            "model": self.model_name,
            "fingerprint": self._fingerprint,
        }
