"""CampusHub: o ponto único de atendimento que interliga os setores.

Para cada pedido:
1. **encaminha** ao setor (classificador semissupervisionado + bandit que aprende com o retorno);
2. **abstém-se** quando a confiança é baixa: o pedido vai para a triagem humana, cujo rótulo realimenta o modelo;
3. **avisa os setores ligados** (ex.: trancamento -> Assistência Estudantil e Bolsas), pelo mapa `CROSS_LINKS`;
4. **responde com a norma**, citando o artigo (RAG extrativo), ou admite que não encontrou.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from campusmind.bandit import LinUCBRouter, make_context
from campusmind.data.synth import CROSS_LINKS, NORMS, SECTORS, Norm


@dataclass
class NormHit:
    norm: Norm
    score: float


@dataclass
class Ticket:
    text: str
    sector: str | None                 # None = triagem humana
    sector_name: str
    confidence: float
    top3: list[tuple[str, float]]
    intent: str | None
    linked: list[tuple[str, str]]      # (setor, motivo)
    answer: NormHit | None
    abstained: bool
    route_source: str                  # "classificador" | "bandit" | "triagem humana"


@dataclass
class CampusHub:
    encoder: object                     # .encode(textos) -> vetores normalizados
    classes: list[str] = field(default_factory=lambda: list(SECTORS))
    abstain_below: float = 0.55
    rag_min_score: float = 0.35
    rag_dense_weight: float = 0.5        # busca híbrida: peso do denso; o resto vai para o léxico (TF-IDF)
    use_bandit: bool = True

    def fit(self, texts_lab: list[str], sectors_lab: list[str], intents_lab: list[str],
            proba_fn=None) -> "CampusHub":
        """`proba_fn` (opcional): função textos -> probabilidades por setor (ex.: SetFitSemi.proba_texts)."""
        E = self.encoder.encode(texts_lab)
        if proba_fn is None:
            clf = LogisticRegression(C=4.0, max_iter=2000).fit(E, sectors_lab)
            idx = [self.classes.index(c) for c in clf.classes_]

            def proba_fn(texts, _clf=clf, _idx=idx):
                P = np.zeros((len(texts), len(self.classes)))
                P[:, _idx] = _clf.predict_proba(self.encoder.encode(texts))
                return P
        self.proba_fn = proba_fn
        self.intent_clf = LogisticRegression(C=4.0, max_iter=2000).fit(E, intents_lab)
        self.pca = PCA(min(16, E.shape[1], len(E) - 1), random_state=0).fit(E)
        self.bandit = LinUCBRouter(len(self.classes), len(self.classes) + self.pca.n_components_ + 1, alpha=1.0)
        norm_texts = [f"{n.title}. {n.text}" for n in NORMS]
        self.norm_emb = self.encoder.encode(norm_texts)
        from campusmind.encoder import TfidfEncoder
        self.lexical = TfidfEncoder(dim=min(64, len(texts_lab) - 1)).fit(list(texts_lab) + norm_texts)
        self.norm_lex = self.lexical.encode(norm_texts)
        return self

    # ------------------------------------------------------------------ atendimento
    def _context(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        P = self.proba_fn(texts)
        return P, make_context(P, self.pca.transform(self.encoder.encode(texts)))

    def handle(self, text: str) -> Ticket:
        P, X = self._context([text])
        p, x = P[0], X[0]
        order = np.argsort(-p)
        top3 = [(self.classes[i], float(p[i])) for i in order[:3]]
        conf = top3[0][1]
        intent = str(self.intent_clf.predict(self.encoder.encode([text]))[0])
        if conf < self.abstain_below:
            sector, source = None, "triagem humana"
        elif self.use_bandit:
            sector, source = self.classes[self.bandit.choose(x)], "bandit"
            if sector == top3[0][0]:
                source = "classificador"
        else:
            sector, source = top3[0][0], "classificador"
        linked = [(s, why) for s, why in CROSS_LINKS.get(intent, []) if s != sector]
        return Ticket(text, sector, SECTORS[sector]["nome"] if sector else "Triagem humana", conf, top3, intent,
                      linked, self.answer(text, sector), sector is None, source)

    def feedback(self, text: str, routed_to: str, resolved_by: str | None, resolved_first_contact: bool) -> None:
        """Retorno do atendimento: alimenta o bandit (e, se souber quem resolveu, o setor certo)."""
        _, X = self._context([text])
        self.bandit.update(X[0], self.classes.index(routed_to), float(resolved_first_contact))
        if not resolved_first_contact and resolved_by:
            self.bandit.update(X[0], self.classes.index(resolved_by), 1.0)

    # ------------------------------------------------------------------ RAG
    def answer(self, text: str, sector: str | None = None) -> NormHit | None:
        """RAG extrativo híbrido (denso + léxico): a norma mais próxima, com bônus se for do setor encaminhado.

        Abstém-se (None) abaixo do limiar: melhor "não encontrei a norma" do que citar a errada.
        """
        s = self.norm_scores(text)
        if sector:
            s = s + 0.05 * np.array([n.sector == sector for n in NORMS])
        i = int(np.argmax(s))
        return NormHit(NORMS[i], float(s[i])) if s[i] >= self.rag_min_score else None

    def norm_scores(self, text: str) -> np.ndarray:
        w = self.rag_dense_weight
        dense = self.norm_emb @ self.encoder.encode([text])[0]
        lex = self.norm_lex @ self.lexical.encode([text])[0]
        return w * dense + (1 - w) * lex
