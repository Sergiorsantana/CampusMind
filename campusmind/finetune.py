"""Ajuste fino contrastivo do encoder pré-treinado (estilo SetFit) + rodada semissupervisionada.

1. **SupCon com poucos rótulos:** aproxima pedidos do mesmo setor e afasta os de setores diferentes,
   ensinando ao modelo genérico o vocabulário da universidade.
2. **Pseudo-rótulos com duas visões:** um pedido sem rótulo só vira exemplo de treino quando a
   regressão logística E o kNN concordam no setor e a confiança está na metade superior.
3. **Nova rodada de SupCon** com os pseudo-rótulos, ponderados pela confiança.

Resultado (experiments/exp3, 2400 pedidos, 2 seeds): 1% de rótulos 0,435 -> 0,506; 2% 0,601 -> 0,649.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from campusmind.encoder import DEFAULT_MODEL


def supcon_train(model, texts: Sequence[str], labels: Sequence[str], weights: Sequence[float] | None = None,
                 epochs: int = 4, batch_size: int = 32, lr: float = 2e-5, tau: float = 0.1, seed: int = 0):
    """Perda contrastiva supervisionada (Khosla et al., 2020) sobre o sentence-transformer."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    texts = np.asarray(list(texts), dtype=object)
    classes = sorted(set(labels))
    Y = torch.tensor([classes.index(c) for c in labels])
    W = torch.ones(len(texts)) if weights is None else torch.tensor(np.asarray(weights), dtype=torch.float)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    prep = getattr(model, "preprocess", None) or model.tokenize
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(epochs):
        perm = rng.permutation(len(texts))
        for k in range(0, len(texts), batch_size):
            b = perm[k:k + batch_size]
            if len(b) < 4:
                continue
            emb = F.normalize(model(dict(prep(list(texts[b]))))["sentence_embedding"], dim=1)
            eye = torch.eye(len(b))
            logits = emb @ emb.T / tau - 1e9 * eye
            logp = logits - torch.logsumexp(logits, dim=1, keepdim=True)
            pos = (Y[b][:, None] == Y[b][None, :]).float() - eye
            n_pos = pos.sum(1)
            ok = n_pos > 0
            if not ok.any():
                continue
            loss = -((pos * logp).sum(1)[ok] / n_pos[ok] * W[b][ok]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


@dataclass
class SetFitSemi:
    """Encoder ajustado + classificador. `proba_texts(textos)` -> probabilidades por setor."""

    model: object
    clf: LogisticRegression
    classes: list[str]
    n_pseudo: int = 0
    pseudo_conf_floor: float = 0.0

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(self.model.encode(list(texts), normalize_embeddings=True, batch_size=128))

    def proba_texts(self, texts: Sequence[str]) -> np.ndarray:
        P = self.clf.predict_proba(self.encode(texts))
        out = np.zeros((len(P), len(self.classes)))
        out[:, [self.classes.index(c) for c in self.clf.classes_]] = P
        return out

    def save(self, path: str | Path) -> None:
        import joblib
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save(str(path / "encoder"))
        joblib.dump({"clf": self.clf, "classes": self.classes, "n_pseudo": self.n_pseudo}, path / "head.joblib")

    @classmethod
    def load(cls, path: str | Path) -> "SetFitSemi":
        import joblib
        from sentence_transformers import SentenceTransformer
        path = Path(path)
        d = joblib.load(path / "head.joblib")
        return cls(SentenceTransformer(str(path / "encoder"), device="cpu"), d["clf"], d["classes"], d["n_pseudo"])


def train_setfit_semi(texts_lab: Sequence[str], y_lab: Sequence[str], texts_unl: Sequence[str],
                      classes: list[str], base_model: str = DEFAULT_MODEL, epochs_lab: int = 8,
                      epochs_pseudo: int = 2, semi: bool = True, seed: int = 0) -> SetFitSemi:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(base_model, device="cpu")
    texts_lab, y_lab, texts_unl = list(texts_lab), np.asarray(list(y_lab)), list(texts_unl)
    model = supcon_train(model, texts_lab, y_lab, epochs=epochs_lab, seed=seed)
    enc = lambda t: np.asarray(model.encode(list(t), normalize_embeddings=True, batch_size=128))  # noqa: E731
    E_lab = enc(texts_lab)
    clf = LogisticRegression(C=4.0, max_iter=2000).fit(E_lab, y_lab)
    if not semi or not texts_unl:
        return SetFitSemi(model, clf, classes)

    E_unl = enc(texts_unl)
    P = clf.predict_proba(E_unl)
    pseudo, conf = clf.classes_[P.argmax(1)], P.max(1)
    knn = KNeighborsClassifier(n_neighbors=min(3, len(E_lab)), metric="cosine").fit(E_lab, y_lab).predict(E_unl)
    floor = float(np.quantile(conf, 0.5))
    ok = (pseudo == knn) & (conf >= floor)  # duas visões concordam + confiança na metade superior
    T = texts_lab + [t for t, k in zip(texts_unl, ok) if k]
    L = np.r_[y_lab, pseudo[ok]]
    model = supcon_train(model, T, L, np.r_[np.ones(len(texts_lab)), conf[ok]], epochs=epochs_pseudo, seed=seed)
    clf = LogisticRegression(C=4.0, max_iter=2000).fit(enc(T), L)
    return SetFitSemi(model, clf, classes, int(ok.sum()), floor)
