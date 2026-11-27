"""Roteamento SEMISSUPERVISIONADO de pedidos para setores.

Cenário real: a universidade tem milhares de pedidos antigos, mas só uma fração pequena
foi rotulada com o setor certo. Comparamos, sobre o MESMO encoder pré-treinado:

- `supervised`  : regressão logística só com os rotulados (baseline);
- `self_training`: pseudo-rótulos de alta confiança nos não rotulados, em rodadas;
- `label_spreading`: propagação de rótulos num grafo kNN dos embeddings.

O `Router` final também se ABSTÉM (manda para triagem humana) quando a confiança é baixa,
e escolhe quais pedidos pedir para um humano rotular (aprendizado ativo por margem).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.semi_supervised import LabelSpreading

METHODS = ("supervised", "self_training", "label_spreading")


def _logreg() -> LogisticRegression:
    return LogisticRegression(C=4.0, max_iter=2000)


def train(X_lab: np.ndarray, y_lab: np.ndarray, X_unl: np.ndarray, method: str, classes: list[str],
          threshold: float = 0.8, rounds: int = 5, max_frac_per_round: float = 0.3):
    """Treina com `method` e devolve uma função X -> probabilidades (n, n_classes) na ordem de `classes`."""
    idx = {c: i for i, c in enumerate(classes)}
    y = np.array([idx[c] for c in y_lab])
    wrap = lambda clf: (lambda X: _align(clf.predict_proba(X), clf.classes_, len(classes)))  # noqa: E731

    if method == "supervised":
        return wrap(_logreg().fit(X_lab, y))

    if method == "self_training":
        X, Y = X_lab, y
        pool = X_unl
        for _ in range(rounds):
            clf = _logreg().fit(X, Y)
            if len(pool) == 0:
                break
            P = _align(clf.predict_proba(pool), clf.classes_, len(classes))
            conf, pred = P.max(1), P.argmax(1)
            ok = np.where(conf >= threshold)[0]
            if len(ok) == 0:
                break
            # adiciona no máximo uma fração por rodada, balanceando por classe (evita deriva p/ classe dominante)
            cap = max(1, int(max_frac_per_round * len(pool) / len(classes)))
            take = []
            for c in range(len(classes)):
                cand = ok[pred[ok] == c]
                take += list(cand[np.argsort(-conf[cand])][:cap])
            take = np.array(sorted(take))
            X, Y = np.vstack([X, pool[take]]), np.r_[Y, pred[take]]
            pool = np.delete(pool, take, axis=0)
        return wrap(_logreg().fit(X, Y))

    if method == "label_spreading":
        X = np.vstack([X_lab, X_unl])
        Y = np.r_[y, -np.ones(len(X_unl), int)]
        ls = LabelSpreading(kernel="knn", n_neighbors=10, alpha=0.2, max_iter=100).fit(X, Y)
        # generaliza para pedidos novos: logística treinada nos rótulos propagados (indução)
        return wrap(_logreg().fit(X, ls.transduction_))

    raise ValueError(method)


def fit_predict_proba(X_lab, y_lab, X_unl, X_eval, method, classes, **kw) -> np.ndarray:
    return train(X_lab, y_lab, X_unl, method, classes, **kw)(X_eval)


def _align(P: np.ndarray, present: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros((len(P), n))
    out[:, present] = P
    return out


@dataclass
class RouteDecision:
    sector: str | None          # None => triagem humana
    confidence: float
    top3: list[tuple[str, float]]
    abstained: bool


@dataclass
class Router:
    classes: list[str]
    method: str = "self_training"
    abstain_below: float = 0.55
    X_lab: np.ndarray | None = None
    y_lab: list[str] = field(default_factory=list)
    X_unl: np.ndarray | None = None

    def fit(self, X_lab: np.ndarray, y_lab: list[str], X_unl: np.ndarray) -> "Router":
        self.X_lab, self.y_lab, self.X_unl = X_lab, list(y_lab), X_unl
        self._proba = train(self.X_lab, np.array(self.y_lab), self.X_unl, self.method, self.classes)
        return self

    def proba(self, X: np.ndarray) -> np.ndarray:
        return self._proba(X)

    def route(self, X: np.ndarray) -> list[RouteDecision]:
        out = []
        for p in self.proba(X):
            order = np.argsort(-p)
            top = [(self.classes[i], float(p[i])) for i in order[:3]]
            conf = top[0][1]
            ab = conf < self.abstain_below
            out.append(RouteDecision(None if ab else top[0][0], conf, top, ab))
        return out

    def query_for_labels(self, X_pool: np.ndarray, k: int = 10) -> np.ndarray:
        """Aprendizado ativo: índices dos pedidos com MENOR margem entre o 1º e o 2º setor."""
        P = np.sort(self.proba(X_pool), axis=1)
        return np.argsort(P[:, -1] - P[:, -2])[:k]

    def add_labels(self, X_new: np.ndarray, y_new: list[str]) -> "Router":
        """Recebe rótulos humanos (da fila de triagem) e retreina."""
        return self.fit(np.vstack([self.X_lab, X_new]), self.y_lab + list(y_new), self.X_unl)


def label_efficiency(X: np.ndarray, y: np.ndarray, classes: list[str], fractions=(0.01, 0.02, 0.05, 0.1),
                     seeds=(0, 1, 2), test_frac: float = 0.3) -> dict[str, dict[float, float]]:
    """Acurácia no teste vs fração rotulada, para cada método (média sobre seeds)."""
    res = {m: {} for m in METHODS}
    n = len(X)
    for f in fractions:
        acc = {m: [] for m in METHODS}
        for s in seeds:
            rng = np.random.default_rng(s)
            perm = rng.permutation(n)
            n_test = int(test_frac * n)
            te, tr = perm[:n_test], perm[n_test:]
            # garante ≥1 exemplo por classe entre os rotulados (cenário realista: alguém rotulou cada setor)
            lab = []
            for c in classes:
                cand = tr[y[tr] == c]
                if len(cand):
                    lab.append(rng.choice(cand))
            extra = max(0, int(f * len(tr)) - len(lab))
            rest = np.setdiff1d(tr, lab)
            lab = np.r_[lab, rng.choice(rest, extra, replace=False)].astype(int)
            unl = np.setdiff1d(tr, lab)
            for m in METHODS:
                P = fit_predict_proba(X[lab], y[lab], X[unl], X[te], m, classes)
                acc[m].append(float((np.array(classes)[P.argmax(1)] == y[te]).mean()))
        for m in METHODS:
            res[m][f] = float(np.mean(acc[m]))
    return res
