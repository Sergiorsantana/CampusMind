"""Avaliação do RAG: acerto da norma citada e abstenção correta, sem ver as perguntas no ajuste."""
from __future__ import annotations

from campusmind.eval.rag_questions import RAG_QUESTIONS


def evaluate_rag(hub, weights=(0.0, 0.5, 1.0)) -> dict[float, dict[str, float]]:
    out = {}
    for w in weights:
        hub.rag_dense_weight = w
        ok = ans = abst_ok = n_in = n_out = 0
        for q, exp in RAG_QUESTIONS:
            hit = hub.answer(q)
            if exp is None:
                n_out += 1
                abst_ok += hit is None
            else:
                n_in += 1
                ans += hit is not None
                ok += hit is not None and hit.norm.doc_id == exp
        out[w] = {"acerto": ok / n_in, "cobertura": ans / n_in, "abstencao_correta": abst_ok / max(n_out, 1)}
    hub.rag_dense_weight = 0.5
    return out
