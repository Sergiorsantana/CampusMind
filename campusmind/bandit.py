"""Aprendizado por REFORÇO: bandit contextual (LinUCB) para o encaminhamento de pedidos.

O classificador aprende com rótulos antigos. Mas a universidade muda: uma portaria transfere um
serviço de setor, um setor fica sobrecarregado, um fluxo é centralizado. O bandit aprende só com o
RETORNO de cada encaminhamento (resolvido no primeiro contato = 1; reencaminhado = 0) e se adapta.

- contexto x = [probabilidades do classificador (n setores), PCA do embedding (d), 1];
- um modelo linear por setor (LinUCB disjunto, Li et al., 2010), com esquecimento exponencial
  (`gamma`) para acompanhar mudanças;
- início a quente: cada setor começa "acreditando" na probabilidade que o classificador dá a ele,
  então no dia 1 o bandit se comporta exatamente como o classificador.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class LinUCBRouter:
    n_arms: int
    dim: int
    alpha: float = 0.3          # exploração
    prior: float = 3.0          # força do início a quente
    gamma: float = 0.995        # esquecimento (1.0 = sem esquecimento)
    A: list = field(default_factory=list)
    b: list = field(default_factory=list)

    def __post_init__(self):
        self.A = [np.eye(self.dim) for _ in range(self.n_arms)]
        self.b = [np.zeros(self.dim) for _ in range(self.n_arms)]
        for a in range(self.n_arms):  # θ_a inicial ≈ prior * e_a  => pontua pela prob. do classificador
            self.b[a][a] = self.prior

    def scores(self, x: np.ndarray) -> np.ndarray:
        out = np.empty(self.n_arms)
        for a in range(self.n_arms):
            Ainv = np.linalg.inv(self.A[a])
            theta = Ainv @ self.b[a]
            out[a] = theta @ x + self.alpha * np.sqrt(x @ Ainv @ x)
        return out

    def choose(self, x: np.ndarray) -> int:
        return int(np.argmax(self.scores(x)))

    def update(self, x: np.ndarray, arm: int, reward: float) -> None:
        if self.gamma < 1.0:  # esquece devagar o passado, voltando em direção ao prior
            for a in range(self.n_arms):
                self.A[a] = self.gamma * self.A[a] + (1 - self.gamma) * np.eye(self.dim)
                prior_b = np.zeros(self.dim)
                prior_b[a] = self.prior
                self.b[a] = self.gamma * self.b[a] + (1 - self.gamma) * prior_b
        self.A[arm] += np.outer(x, x)
        self.b[arm] += reward * x


def make_context(P: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Contexto do bandit: probabilidades do classificador + embedding reduzido + viés."""
    return np.hstack([P, Z, np.ones((len(P), 1))])


def simulate_stream(P: np.ndarray, Z: np.ndarray, intents: np.ndarray, sectors: np.ndarray, classes: list[str],
                    drift: dict[str, str] | None = None, drift_at: float = 0.5, seed: int = 0,
                    router: LinUCBRouter | None = None, resolver_feedback: float = 0.0) -> dict[str, np.ndarray]:
    """Fluxo de pedidos. Após `drift_at`, as intenções em `drift` passam a ser resolvidas por outro setor.

    `resolver_feedback` = probabilidade de, num encaminhamento errado, o sistema saber qual setor
    resolveu o pedido no fim (o pedido foi reencaminhado e fechado lá). Com 0, é um bandit puro: só se sabe
    "deu certo / não deu certo" para o setor escolhido.

    Retorna as recompensas (1 = resolvido no 1º contato) do classificador fixo e do bandit.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(P))
    X = make_context(P, Z)
    router = router or LinUCBRouter(len(classes), X.shape[1])
    cut = int(drift_at * len(order))
    static, bandit = np.zeros(len(order)), np.zeros(len(order))
    for t, i in enumerate(order):
        right = sectors[i]
        if drift and t >= cut and intents[i] in drift:
            right = drift[intents[i]]
        r_static = float(classes[int(P[i].argmax())] == right)
        a = router.choose(X[i])
        r = float(classes[a] == right)
        router.update(X[i], a, r)
        if r == 0 and resolver_feedback > 0 and rng.random() < resolver_feedback:
            router.update(X[i], classes.index(right), 1.0)  # o setor que resolveu de fato informa
        static[t], bandit[t] = r_static, r
    return {"static": static, "bandit": bandit, "cut": np.array(cut)}


def moving_rate(r: np.ndarray, w: int = 100) -> np.ndarray:
    c = np.cumsum(np.r_[0, r])
    return np.array([(c[i] - c[max(0, i - w)]) / max(1, min(w, i)) for i in range(1, len(c))])
