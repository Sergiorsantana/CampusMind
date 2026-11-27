# CampusMind: estado do projeto (pausado em 27/11/2026)

## Ideia
Uma IA que conecta os setores da universidade (graduação, pós-graduação e serviços transversais):
1. **Modelo pré-treinado** (sentence-transformers `paraphrase-multilingual-MiniLM-L12-v2`) para entender os pedidos em português.
2. **Semissupervisionado:** encaminha cada pedido ao setor certo usando poucos pedidos rotulados e muitos sem rótulo, se abstém quando a confiança é baixa (o pedido vai para triagem humana) e faz aprendizado ativo.
3. **Reforço** (ainda não feito): um bandit contextual (LinUCB) que aprende com o retorno ("resolvido" ou "reencaminhado") e se adapta quando um fluxo da universidade muda no meio do semestre.
4. **RAG com citações** (ainda não feito) sobre normas fictícias (`NORMS`).
5. **Ligações entre setores** (`CROSS_LINKS`): por exemplo, um trancamento avisa a Assistência Estudantil e as Bolsas.

## Pronto
- `campusmind/data/synth.py`: 8 setores, 18 intenções, pedidos com ruído realista, normas e ligações entre setores (tudo sintético, por causa da LGPD).
- `campusmind/encoder.py`: encoder pré-treinado com cache em disco, mais um fallback TF-IDF+SVD para rodar sem rede.
- `campusmind/semisup.py`: métodos supervisionado, self-training e label spreading; `Router` com abstenção, aprendizado ativo (por margem) e `label_efficiency`.

## Resultados até agora (2400 pedidos, teste com 30%, média de 3 seeds)
| encoder | método | 1% | 2% | 5% | 10% |
|---|---|---|---|---|---|
| pré-treinado congelado | supervisionado | 0,446 | 0,612 | 0,747 | 0,848 |
| pré-treinado congelado | self-training | 0,446 | 0,612 | 0,669 | 0,816 |
| pré-treinado congelado | label spreading | 0,391 | 0,470 | 0,660 | 0,836 |
| TF-IDF | supervisionado | 0,372 | 0,574 | 0,756 | 0,909 |
| TF-IDF | cluster-then-label | 0,489 | 0,635 | 0,796 | 0,832 |

**Conclusão honesta:** o self-training e o label spreading ingênuos não ajudam (o modelo confirma os próprios erros).
O modelo pré-treinado **congelado** não conhece o vocabulário acadêmico.

## Experimento 3: ajuste fino estilo SetFit + semissupervisionado (2 seeds, ~90 s por rodada em CPU)
| rótulos | pré-treinado congelado | + ajuste fino SupCon | + pseudo-rótulos (logreg e kNN concordam) |
|---|---|---|---|
| 1% | 0,435 | 0,488 | **0,506** |
| 2% | 0,601 | 0,609 | **0,649** |
| 5% | 0,741 | **0,784** | 0,780 |

Precisão dos pseudo-rótulos: cerca de 0,74 com 1%, 0,87 com 2% e 0,92 com 5% de rótulos.
**Leitura:** com poucos rótulos (1–2%), o ajuste fino mais os pseudo-rótulos é o único caminho que melhora
(+7 e +5 pontos sobre o congelado). Com 5%, a parte semissupervisionada já não acrescenta.
Ideias: limiar adaptativo para os pseudo-rótulos, mais rodadas e mais épocas, e combinar com TF-IDF.

## Próximo passo
Ajuste fino contrastivo do encoder no estilo **SetFit** (perda SupCon), com os poucos rótulos, mais uma rodada
semissupervisionada com pseudo-rótulos usados só quando a regressão logística e o kNN **concordam**.
O script do experimento está em `experiments/exp3_setfit_semisup.py`.

Depois: bandit (RL), RAG com citações, app em Streamlit, testes, README e repositório no GitHub.

## Ambiente
- Precisa do Hugging Face liberado na rede (o ambiente cloud "CampusMind (Hugging Face)" foi criado para isso).
- `pip install torch sentence-transformers scikit-learn numpy pandas scipy streamlit pytest`
- Defina `HF_HUB_DISABLE_XET=1` se o download do modelo falhar.
