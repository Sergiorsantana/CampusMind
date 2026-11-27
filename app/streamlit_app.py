"""CampusMind: app Streamlit.   streamlit run app/streamlit_app.py"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from campusmind.cli import build_hub  # noqa: E402
from campusmind.data.synth import CROSS_LINKS, NORMS, SECTORS  # noqa: E402

st.set_page_config(page_title="CampusMind", page_icon="🎓", layout="wide")


@st.cache_resource(show_spinner="Carregando o modelo…")
def get_hub(encoder: str, use_finetuned: bool):
    model = ROOT / "models" / "setfit"
    return build_hub(encoder, model_dir=str(model) if use_finetuned and model.exists() else None)


with st.sidebar:
    st.title("🎓 CampusMind")
    st.caption("Um atendimento único que interliga graduação, pós-graduação e serviços.")
    encoder = st.selectbox("Encoder", ["auto", "pretrained", "tfidf"],
                           help="'auto' usa o modelo pré-treinado se ele estiver disponível; senão TF-IDF.")
    finetuned = st.toggle("Usar modelo ajustado (SetFit + pseudo-rótulos)",
                          value=(ROOT / "models" / "setfit").exists(),
                          disabled=not (ROOT / "models" / "setfit").exists(),
                          help="Gere com: campusmind train --labels 0.02")
    st.caption("⚠️ Universidade, pedidos e normas **fictícios** (LGPD).")

hub = get_hub(encoder, finetuned)
if "log" not in st.session_state:
    st.session_state.log = []

tab_at, tab_tri, tab_map, tab_norm = st.tabs(["💬 Atendimento", "🧑‍💼 Triagem humana", "🔗 Mapa de setores",
                                              "📜 Normas"])

with tab_at:
    exemplos = ["quero trancar a matrícula mas tenho auxílio moradia, perco?",
                "qual o prazo pra depositar a dissertação depois da defesa?",
                "a empresa pediu o TCE do estágio, onde assino?",
                "minha bolsa CAPES não caiu esse mês",
                "não consigo entrar no SIGAA",
                "qual o cardápio do RU amanhã?"]
    ex = st.selectbox("Exemplos", ["—"] + exemplos)
    text = st.text_area("Pedido do aluno / servidor", value="" if ex == "—" else ex, height=80)
    if text.strip():
        t = hub.handle(text)
        st.markdown(f"#### ➜ {t.sector_name}")
        c2, c3 = st.columns(2)
        c2.metric("Confiança", f"{t.confidence:.0%}")
        c3.metric("Decisão via", t.route_source)
        if t.abstained:
            st.warning("Confiança baixa: o pedido vai para a **triagem humana**, e o rótulo dado lá realimenta o modelo.")
        if t.linked:
            st.markdown("**🔗 Setores que também precisam saber**")
            for s, why in t.linked:
                st.markdown(f"- **{SECTORS[s]['nome']}**: {why}")
        st.markdown("**📜 Norma aplicável**")
        if t.answer:
            st.info(f"**[{t.answer.norm.doc_id}] {t.answer.norm.title}**: {t.answer.norm.text}")
        else:
            st.caption("Nenhuma norma encontrada com segurança. Prefiro não citar uma norma errada.")
        with st.expander("Top-3 setores"):
            st.dataframe(pd.DataFrame([(SECTORS[s]["nome"], f"{p:.1%}") for s, p in t.top3],
                                      columns=["setor", "probabilidade"]), hide_index=True)

        if t.sector:
            st.markdown("**Retorno do atendimento** (alimenta o aprendizado por reforço)")
            b1, b2 = st.columns(2)
            if b1.button("✅ Resolvido no 1º contato"):
                hub.feedback(text, t.sector, None, True)
                st.session_state.log.append((text, t.sector, "resolvido"))
                st.success("Obrigado! O bandit reforçou esse encaminhamento.")
            outro = b2.selectbox("❌ Foi resolvido por outro setor:", ["—"] + [s for s in SECTORS if s != t.sector],
                                 format_func=lambda s: s if s == "—" else SECTORS[s]["nome"])
            if outro != "—" and b2.button("Registrar reencaminhamento"):
                hub.feedback(text, t.sector, outro, False)
                st.session_state.log.append((text, t.sector, f"reencaminhado -> {outro}"))
                st.success("Registrado: na próxima vez, pedidos parecidos tendem a ir direto para "
                           f"{SECTORS[outro]['nome']}.")
        elif (text, None, "triagem") not in st.session_state.log:
            st.session_state.log.append((text, None, "triagem"))

with tab_tri:
    st.markdown("Pedidos em que o modelo tem **menos certeza**. Rotulá-los é o que mais melhora o modelo "
                "(aprendizado ativo).")
    pend = [(tx, s, st_) for tx, s, st_ in st.session_state.log if st_ == "triagem"]
    if not pend:
        st.caption("Nenhum pedido aguardando triagem nesta sessão.")
    for i, (tx, _, _) in enumerate(pend[-10:]):
        st.write(f"• {tx}")
    st.markdown("**Histórico de retornos desta sessão**")
    st.dataframe(pd.DataFrame(st.session_state.log, columns=["pedido", "setor", "resultado"]), hide_index=True)

with tab_map:
    st.markdown("Quando um pedido chega a um setor, quem mais precisa saber, e por quê:")
    rows = [(intent, SECTORS[s]["nome"], why) for intent, links in CROSS_LINKS.items() for s, why in links]
    st.dataframe(pd.DataFrame(rows, columns=["tipo de pedido", "avisar", "motivo"]), hide_index=True,
                 width="stretch")
    st.markdown("**Setores**")
    st.dataframe(pd.DataFrame([(k, v["nome"], v["nivel"]) for k, v in SECTORS.items()],
                              columns=["id", "setor", "nível"]), hide_index=True, width="stretch")

with tab_norm:
    for n in NORMS:
        st.markdown(f"**[{n.doc_id}] {n.title}**  \n{n.text}  \n*Setor: {SECTORS[n.sector]['nome']}*")
