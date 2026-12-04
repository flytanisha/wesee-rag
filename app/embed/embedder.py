"""Embedding model behind one small interface, so it can be swapped without touching other code."""

from __future__ import annotations

from functools import lru_cache
from typing import Protocol

import numpy as np

from app.config import get_settings


class Embedder(Protocol):
    dim: int

    def count_tokens(self, text: str) -> int: ...
    def embed_documents(self, texts: list[str], titles: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class EmbeddingGemma2:
    """google/embeddinggemma-2, text-only, run locally with sentence-transformers.

    Prompts follow the model card:
      query:    "task: question answering | query: {question}"   (prompt_name="QuestionAnswering")
      document: "title: {title} | text: {content}"
    Vectors are L2-normalised (cosine similarity == inner product).
    """

    MAX_SEQ = 8192

    def __init__(self, model_id: str, dim: int = 768, device: str = "", token: str | None = None,
                 query_prompt: str = "QuestionAnswering"):
        import torch
        from sentence_transformers import SentenceTransformer

        device = device or ("cuda" if torch.cuda.is_available()
                            else "mps" if torch.backends.mps.is_available() else "cpu")
        self.model = SentenceTransformer(
            model_id, device=device, token=token,
            config_kwargs={"vision_config": None, "audio_config": None},  # text-only: 740M -> 270M params
        )
        self.model.max_seq_length = self.MAX_SEQ
        self.tokenizer = self.model.tokenizer
        self.dim = dim
        self.device = device
        self.query_prompt = query_prompt

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def _post(self, vecs: np.ndarray) -> np.ndarray:
        vecs = np.asarray(vecs, dtype=np.float32)
        if vecs.shape[-1] != self.dim:  # Matryoshka truncation: keep leading dims, then re-normalise
            vecs = vecs[..., : self.dim]
        norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
        return vecs / np.clip(norms, 1e-12, None)

    def embed_documents(self, texts: list[str], titles: list[str], batch_size: int = 16) -> np.ndarray:
        inputs = [f"title: {t or 'none'} | text: {x}" for t, x in zip(titles, texts)]
        return self._post(self.model.encode(inputs, batch_size=batch_size, convert_to_numpy=True,
                                            normalize_embeddings=True, show_progress_bar=False))

    def embed_query(self, text: str) -> np.ndarray:
        return self._post(self.model.encode(text, prompt_name=self.query_prompt, convert_to_numpy=True,
                                            normalize_embeddings=True))


@lru_cache
def get_embedder() -> Embedder:
    s = get_settings()
    return EmbeddingGemma2(s.embed_model_id, dim=s.embed_dim, device=s.embed_device,
                           token=s.hf_token.get_secret_value() or None)
