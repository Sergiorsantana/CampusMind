"""Encoder de texto.

- `PretrainedEncoder`: modelo pré-treinado multilíngue (sentence-transformers), padrão.
- `TfidfEncoder`: fallback leve (n-gramas de caracteres + SVD), usado em CI/testes ou
  quando o modelo não pode ser baixado. Mesmo contrato: textos -> vetores L2-normalizados.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

DEFAULT_MODEL = os.getenv("CAMPUSMIND_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")


class Encoder(Protocol):
    name: str

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


def _norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


class PretrainedEncoder:
    """Sentence-transformer pré-treinado, com cache em disco dos embeddings (por hash do texto)."""

    def __init__(self, model_name: str = DEFAULT_MODEL, cache_dir: str | Path | None = ".cache/emb"):
        from sentence_transformers import SentenceTransformer  # import tardio: dependência opcional

        self.model = SentenceTransformer(model_name, device="cpu")
        self.name = model_name.split("/")[-1]
        self.cache = Path(cache_dir) if cache_dir else None
        if self.cache:
            self.cache.mkdir(parents=True, exist_ok=True)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        if not self.cache:
            return np.asarray(self.model.encode(texts, normalize_embeddings=True, batch_size=64))
        key = hashlib.sha1(("\n".join(texts) + self.name).encode()).hexdigest()[:16]
        f = self.cache / f"{key}.npy"
        if f.exists():
            return np.load(f)
        emb = np.asarray(self.model.encode(texts, normalize_embeddings=True, batch_size=64))
        np.save(f, emb)
        return emb


class TfidfEncoder:
    """Fallback sem rede: TF-IDF de n-gramas de caracteres + SVD (LSA), ajustado no primeiro corpus."""

    name = "tfidf-lsa"

    def __init__(self, dim: int = 128):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)
        self.svd = TruncatedSVD(dim, random_state=0)
        self.fitted = False

    def fit(self, texts: Sequence[str]) -> "TfidfEncoder":
        self.svd.fit(self.vec.fit_transform(texts))
        self.fitted = True
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not self.fitted:
            self.fit(texts)
        return _norm(self.svd.transform(self.vec.transform(texts)))


def get_encoder(kind: str = "auto") -> Encoder:
    if kind == "tfidf":
        return TfidfEncoder()
    try:
        return PretrainedEncoder()
    except Exception as e:  # sem rede / sem torch
        if kind == "pretrained":
            raise
        print(f"[campusmind] modelo pré-treinado indisponível ({type(e).__name__}); usando TF-IDF")
        return TfidfEncoder()
