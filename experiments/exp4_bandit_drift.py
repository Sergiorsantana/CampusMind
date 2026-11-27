"""Exp. 4: classificador fixo vs bandit LinUCB quando um fluxo muda no meio do semestre."""
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from campusmind.bandit import simulate_stream  # noqa: E402
from campusmind.data.synth import SECTORS, generate_requests  # noqa: E402
from campusmind.encoder import get_encoder  # noqa: E402

DRIFT = {"estagio_termo": "coord_grad", "auxilio_pos": "bolsas_pesquisa"}
kind = sys.argv[1] if len(sys.argv) > 1 else "tfidf"
classes = list(SECTORS)
train = generate_requests(800, seed=1)
stream = generate_requests(4000, seed=2)
enc = get_encoder(kind)
if hasattr(enc, "fit"):
    enc.fit([r.text for r in train + stream])
Etr, Est = enc.encode([r.text for r in train]), enc.encode([r.text for r in stream])
clf = LogisticRegression(C=4, max_iter=2000).fit(Etr, [r.sector for r in train])
P = np.zeros((len(stream), len(classes)))
P[:, [classes.index(c) for c in clf.classes_]] = clf.predict_proba(Est)
Z = PCA(16, random_state=0).fit(Etr).transform(Est)
intents = np.array([r.intent for r in stream])
sectors = np.array([r.sector for r in stream])
aff = np.isin(intents, list(DRIFT))
from campusmind.bandit import LinUCBRouter  # noqa: E402
CONFIGS = {"puro a=0.3": dict(alpha=0.3, fb=0.0), "puro a=1.0": dict(alpha=1.0, fb=0.0),
           "puro a=2.0": dict(alpha=2.0, fb=0.0), "retorno 30%": dict(alpha=0.3, fb=0.3),
           "retorno 70%": dict(alpha=0.3, fb=0.7)}
for (name, cfg), seed in [(c, s) for c in CONFIGS.items() for s in (0, 1, 2)]:
    router = LinUCBRouter(len(classes), len(classes) + Z.shape[1] + 1, alpha=cfg["alpha"])
    res = simulate_stream(P, Z, intents, sectors, classes, drift=DRIFT, seed=seed, router=router,
                          resolver_feedback=cfg["fb"])
    cut = int(res["cut"])
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(P))
    a_after = aff[order][cut:]
    s, b = res["static"], res["bandit"]
    last = slice(len(s) - 1000, len(s))
    print(f"[{name:12s} s{seed}] antes: fixo {s[:cut].mean():.3f} bandit {b[:cut].mean():.3f} | "
          f"depois: fixo {s[cut:].mean():.3f} bandit {b[cut:].mean():.3f} | "
          f"intenções afetadas (depois): fixo {s[cut:][a_after].mean():.3f} bandit {b[cut:][a_after].mean():.3f} | "
          f"últimos 1000: fixo {s[last].mean():.3f} bandit {b[last].mean():.3f}")
