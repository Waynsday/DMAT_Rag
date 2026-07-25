"""Section 3.2 — embedding backends.

The framework default is snowflake-arctic-embed-m-v1.5 served through
sentence-transformers. A deterministic latent-semantic-analysis backend is
provided for environments with no access to model weights; it exists solely so
that the pipeline and the governance layer can be validated, and it labels
itself as a stub in the audit event.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .config import EmbeddingConfig


class Embedder(Protocol):
    model_id: str
    quantization: str
    dim: int

    def encode_documents(self, texts: list[str]) -> np.ndarray: ...

    def encode_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Framework default (Section 3.2)."""

    def __init__(self, cfg: EmbeddingConfig):
        from sentence_transformers import SentenceTransformer

        self.cfg = cfg
        self.model_id = cfg.model_id
        self.quantization = cfg.quantization
        self._model = SentenceTransformer(cfg.model_id)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self._model.encode(
                texts,
                batch_size=self.cfg.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )

    def encode_query(self, text: str) -> np.ndarray:
        return np.asarray(
            self._model.encode(
                [self.cfg.query_prefix + text],
                normalize_embeddings=True,
                show_progress_bar=False,
            )[0],
            dtype=np.float32,
        )


class LSAStubEmbedder:
    """Validation-only dense encoder: TF-IDF followed by truncated SVD.

    Deterministic, requires no downloaded weights, and produces a genuine dense
    vector space, which is sufficient to exercise the indexing, fusion and audit
    paths. It is not a substitute for a trained sentence encoder and must never
    be used to produce reported quality results.
    """

    def __init__(self, cfg: EmbeddingConfig, dim: int = 256):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import Normalizer

        self.cfg = cfg
        self.model_id = cfg.model_id
        self.quantization = cfg.quantization
        self._requested_dim = dim
        self._pipe = make_pipeline(
            TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=1),
            TruncatedSVD(n_components=dim, random_state=0),
            Normalizer(copy=False),
        )
        self.dim = dim
        self._fitted = False

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        n_features_cap = max(2, min(self._requested_dim, len(texts) - 1))
        self._pipe.named_steps["truncatedsvd"].n_components = n_features_cap
        mat = self._pipe.fit_transform(texts)
        self._fitted = True
        self.dim = int(mat.shape[1])
        return np.asarray(mat, dtype=np.float32)

    def encode_query(self, text: str) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("encode_documents must be called before encode_query")
        return np.asarray(self._pipe.transform([text])[0], dtype=np.float32)


def build_embedder(cfg: EmbeddingConfig) -> Embedder:
    if cfg.backend == "sentence-transformers":
        return SentenceTransformerEmbedder(cfg)
    if cfg.backend == "lsa-stub":
        return LSAStubEmbedder(cfg)
    raise ValueError(f"unknown embedding backend {cfg.backend!r}")
