"""CLI do CampusMind.

    campusmind ask "quero trancar a matrícula e tenho auxílio moradia"
    campusmind eval                       # benchmarks rápidos (TF-IDF, sem GPU)
    campusmind eval --encoder pretrained  # com o modelo pré-treinado
    campusmind train --labels 0.02 --out models/setfit   # ajuste fino estilo SetFit + pseudo-rótulos
"""
from __future__ import annotations

import argparse

import numpy as np

from campusmind.data.synth import NORMS, SECTORS, generate_requests


def build_hub(encoder_kind: str = "auto", n_train: int = 800, model_dir: str | None = None):
    from campusmind.encoder import TfidfEncoder, get_encoder
    from campusmind.hub import CampusHub

    reqs = generate_requests(n_train, seed=1)
    enc = get_encoder(encoder_kind)
    if isinstance(enc, TfidfEncoder):
        enc.fit([r.text for r in reqs] + [f"{n.title}. {n.text}" for n in NORMS])
    proba_fn = None
    if model_dir:
        from campusmind.finetune import SetFitSemi
        proba_fn = SetFitSemi.load(model_dir).proba_texts
    return CampusHub(enc).fit([r.text for r in reqs], [r.sector for r in reqs], [r.intent for r in reqs], proba_fn)


def print_ticket(t) -> None:
    print(f"\n📨 {t.text}")
    if t.abstained:
        print(f"   ➜ TRIAGEM HUMANA (confiança {t.confidence:.0%} abaixo do limiar). Sugestões: "
              + ", ".join(f"{SECTORS[s]['nome']} {p:.0%}" for s, p in t.top3))
    else:
        print(f"   ➜ {t.sector_name}  (confiança {t.confidence:.0%}, via {t.route_source})")
    for s, why in t.linked:
        print(f"   🔗 avisar {SECTORS[s]['nome']}: {why}")
    if t.answer:
        print(f"   📜 [{t.answer.norm.doc_id}] {t.answer.norm.text}")
    else:
        print("   📜 nenhuma norma encontrada com segurança")


def run_eval(encoder_kind: str) -> None:
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression

    from campusmind.bandit import LinUCBRouter, simulate_stream
    from campusmind.encoder import TfidfEncoder, get_encoder
    from campusmind.eval.rag_eval import evaluate_rag
    from campusmind.semisup import label_efficiency

    classes = list(SECTORS)
    reqs = generate_requests(2400)
    enc = get_encoder(encoder_kind)
    if isinstance(enc, TfidfEncoder):
        enc.fit([r.text for r in reqs])
    X, y = enc.encode([r.text for r in reqs]), np.array([r.sector for r in reqs])
    print(f"encoder: {enc.name}\n\n1) Encaminhamento com poucos rótulos (acurácia; 2400 pedidos, teste 30%, 3 seeds)")
    for m, d in label_efficiency(X, y, classes, fractions=(0.01, 0.02, 0.05, 0.1)).items():
        print(f"   {m:16s} " + "  ".join(f"{f:.0%}: {v:.3f}" for f, v in d.items()))

    print("\n2) Aprendizado por reforço: mudança de fluxo no meio do semestre (estágio -> coordenação; "
          "auxílio da pós -> bolsas)")
    drift = {"estagio_termo": "coord_grad", "auxilio_pos": "bolsas_pesquisa"}
    train, stream = generate_requests(800, seed=1), generate_requests(4000, seed=2)
    if isinstance(enc, TfidfEncoder):
        enc.fit([r.text for r in train + stream])
    Etr, Est = enc.encode([r.text for r in train]), enc.encode([r.text for r in stream])
    clf = LogisticRegression(C=4, max_iter=2000).fit(Etr, [r.sector for r in train])
    P = np.zeros((len(stream), len(classes)))
    P[:, [classes.index(c) for c in clf.classes_]] = clf.predict_proba(Est)
    Z = PCA(16, random_state=0).fit(Etr).transform(Est)
    intents, sectors = np.array([r.intent for r in stream]), np.array([r.sector for r in stream])
    for name, alpha, fb in (("bandit puro", 1.0, 0.0), ("bandit + retorno do setor (30%)", 1.0, 0.3)):
        rs = [simulate_stream(P, Z, intents, sectors, classes, drift, seed=s,
                              router=LinUCBRouter(len(classes), len(classes) + 17, alpha=alpha),
                              resolver_feedback=fb) for s in (0, 1, 2)]
        st = np.mean([r["static"][-1000:].mean() for r in rs])
        bd = np.mean([r["bandit"][-1000:].mean() for r in rs])
        print(f"   últimos 1000 pedidos, resolvidos no 1º contato: classificador fixo {st:.3f} | {name} {bd:.3f}")

    print("\n3) Respostas com norma citada (15 perguntas + 1 fora do escopo)")
    hub = build_hub(encoder_kind)
    for w, d in evaluate_rag(hub).items():
        label = {0.0: "só léxico (TF-IDF)", 0.5: "híbrido", 1.0: "só denso"}[w]
        print(f"   {label:20s} acerto {d['acerto']:.2f} · cobertura {d['cobertura']:.2f} · "
              f"abstenção correta {d['abstencao_correta']:.2f}")


def run_train(labels: float, out: str, seed: int = 0) -> None:
    from campusmind.finetune import train_setfit_semi

    reqs = generate_requests(2400)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(reqs))
    test, pool = perm[:720], perm[720:]
    classes = list(SECTORS)
    lab = [int(rng.choice([i for i in pool if reqs[i].sector == c])) for c in classes]
    extra = max(0, int(labels * len(pool)) - len(lab))
    lab += list(rng.choice(np.setdiff1d(pool, lab), extra, replace=False))
    unl = np.setdiff1d(pool, lab)
    model = train_setfit_semi([reqs[i].text for i in lab], [reqs[i].sector for i in lab],
                              [reqs[i].text for i in unl], classes, seed=seed)
    P = model.proba_texts([reqs[i].text for i in test])
    acc = float((np.array(classes)[P.argmax(1)] == np.array([reqs[i].sector for i in test])).mean())
    model.save(out)
    print(f"{len(lab)} rótulos ({labels:.0%}) + {model.n_pseudo} pseudo-rótulos -> acurácia no teste {acc:.3f}. "
          f"Modelo salvo em {out}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="campusmind")
    p.add_argument("--encoder", default="auto", choices=["auto", "pretrained", "tfidf"])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask")
    a.add_argument("text", nargs="+")
    a.add_argument("--model", help="pasta de um modelo treinado com `campusmind train`")
    sub.add_parser("eval")
    t = sub.add_parser("train")
    t.add_argument("--labels", type=float, default=0.02)
    t.add_argument("--out", default="models/setfit")
    args = p.parse_args(argv)
    if args.cmd == "ask":
        hub = build_hub(args.encoder, model_dir=args.model)
        for text in args.text:
            print_ticket(hub.handle(text))
    elif args.cmd == "eval":
        run_eval(args.encoder)
    elif args.cmd == "train":
        run_train(args.labels, args.out)


if __name__ == "__main__":
    main()
