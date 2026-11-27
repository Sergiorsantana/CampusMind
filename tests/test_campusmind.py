import numpy as np
import pytest

from campusmind.bandit import LinUCBRouter, simulate_stream
from campusmind.data.synth import CROSS_LINKS, NORMS, SECTORS, generate_requests
from campusmind.encoder import TfidfEncoder
from campusmind.eval.rag_eval import evaluate_rag
from campusmind.hub import CampusHub
from campusmind.semisup import Router, label_efficiency

CLASSES = list(SECTORS)


@pytest.fixture(scope="module")
def data():
    reqs = generate_requests(1200, seed=0)
    enc = TfidfEncoder().fit([r.text for r in reqs] + [f"{n.title}. {n.text}" for n in NORMS])
    X = enc.encode([r.text for r in reqs])
    return reqs, enc, X, np.array([r.sector for r in reqs])


@pytest.fixture(scope="module")
def hub(data):
    reqs, enc, _, _ = data
    return CampusHub(enc).fit([r.text for r in reqs], [r.sector for r in reqs], [r.intent for r in reqs])


def test_synthetic_data_covers_all_sectors_and_links_are_valid():
    reqs = generate_requests(500, seed=3)
    assert {r.sector for r in reqs} == set(SECTORS)
    assert len({r.text for r in reqs}) > 300  # ruído gera variedade
    for links in CROSS_LINKS.values():
        assert all(s in SECTORS for s, _ in links)
    assert all(n.sector in SECTORS for n in NORMS)


def test_label_efficiency_improves_with_more_labels(data):
    _, _, X, y = data
    res = label_efficiency(X, y, CLASSES, fractions=(0.02, 0.1), seeds=(0,))
    assert res["supervised"][0.1] > res["supervised"][0.02]


def test_router_abstains_and_active_learning(data):
    _, _, X, y = data
    lab = np.r_[[np.where(y == c)[0][0] for c in CLASSES], np.arange(8, 40)]
    unl = np.setdiff1d(np.arange(len(y)), lab)
    r = Router(CLASSES, method="supervised", abstain_below=0.9).fit(X[lab], list(y[lab]), X[unl])
    dec = r.route(X[unl[:200]])
    assert any(d.abstained for d in dec) and all(d.sector is None for d in dec if d.abstained)
    q = r.query_for_labels(X[unl], k=5)
    before = len(r.y_lab)
    r.add_labels(X[unl][q], list(y[unl][q]))
    assert len(r.y_lab) == before + 5


def test_bandit_warm_start_matches_classifier_and_adapts_to_drift(data):
    reqs, enc, X, y = data
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(C=4, max_iter=2000).fit(X[:600], y[:600])
    P = np.zeros((600, len(CLASSES)))
    P[:, [CLASSES.index(c) for c in clf.classes_]] = clf.predict_proba(X[600:])
    Z = X[600:, :8]
    intents = np.array([r.intent for r in reqs[600:]])
    drift = {"estagio_termo": "coord_grad"}
    res = simulate_stream(P, Z, intents, y[600:], CLASSES, drift, seed=0,
                          router=LinUCBRouter(len(CLASSES), len(CLASSES) + 9, alpha=1.0), resolver_feedback=0.3)
    cut = int(res["cut"])
    assert res["bandit"][:cut].mean() >= res["static"][:cut].mean() - 0.02   # não piora antes da mudança
    assert res["bandit"][-150:].mean() > res["static"][-150:].mean()         # recupera depois


def test_hub_routes_links_and_cites(hub):
    t = hub.handle("quero trancar a matrícula do semestre")
    assert t.sector == "registro_grad" or t.abstained
    assert t.intent == "trancamento"
    assert {s for s, _ in t.linked} >= {"assist_estudantil"}
    assert t.answer is not None and t.answer.norm.doc_id == "RG-Grad Art. 42"


def test_rag_cites_right_norm_and_abstains_off_topic(hub):
    res = evaluate_rag(hub, weights=(0.5,))[0.5]
    assert res["acerto"] >= 0.9 and res["abstencao_correta"] == 1.0
    assert hub.answer("qual o cardápio do restaurante universitário amanhã?") is None


def test_feedback_updates_bandit(hub):
    import copy
    h = copy.deepcopy(hub)
    text = "preciso assinar o termo de compromisso de estágio"
    before = h.bandit.scores(h._context([text])[1][0]).copy()
    for _ in range(30):
        h.feedback(text, "estagio", "coord_grad", resolved_first_contact=False)
    after = h.bandit.scores(h._context([text])[1][0])
    i_e, i_c = CLASSES.index("estagio"), CLASSES.index("coord_grad")
    assert after[i_c] - after[i_e] > before[i_c] - before[i_e]
