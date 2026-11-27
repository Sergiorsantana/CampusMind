# 🎓 CampusMind

[![ci](https://github.com/Sergiorsantana/CampusMind/actions/workflows/ci.yml/badge.svg)](https://github.com/Sergiorsantana/CampusMind/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Uma IA que interliga os setores da universidade (graduação, pós-graduação e serviços) com um modelo
pré-treinado, aprendizado semissupervisionado e aprendizado por reforço.**

Hoje, um aluno com uma dúvida manda e-mail para o setor errado, espera, é reencaminhado e espera de novo. Os setores
não se falam: quem tranca a matrícula pode perder o auxílio moradia sem que a Assistência Estudantil fique sabendo. O
CampusMind é um **ponto único de atendimento** que:

1. **encaminha** cada pedido ao setor certo, aprendendo com **poucos exemplos rotulados** (semissupervisionado);
2. **se adapta sozinho** quando um fluxo muda, aprendendo com o retorno de cada atendimento (reforço);
3. **avisa os setores ligados** ao pedido (por exemplo, trancamento → Assistência Estudantil e Bolsas);
4. **responde citando a norma** (artigo e resolução), ou admite que não encontrou;
5. **se abstém** quando não tem certeza: o pedido vai para a triagem humana, e o rótulo dado lá realimenta o modelo.

![Atendimento](docs/img/atendimento.png)

> ⚠️ A universidade, os pedidos e as normas deste repositório são **fictícios** e gerados por código, por causa da
> LGPD. Os resultados abaixo validam a lógica dos métodos, não o desempenho com dados reais.

## Arquitetura

```
 pedido ─► encoder PRÉ-TREINADO (paraphrase-multilingual-MiniLM-L12-v2)
             │  ajuste fino contrastivo com poucos rótulos (estilo SetFit)
             │  + pseudo-rótulos onde duas visões concordam  ◄── SEMISSUPERVISIONADO
             ▼
     probabilidades por setor ──► abaixo do limiar? ──► TRIAGEM HUMANA ──► novo rótulo (aprendizado ativo)
             │
             ▼
     bandit contextual LinUCB  ◄── retorno: "resolvido de primeira?" / "quem resolveu?"   ◄── REFORÇO
             │
             ├──► setor responsável
             ├──► setores ligados (mapa entre setores)
             └──► norma citada (RAG híbrido: denso + léxico, com abstenção)
```

## Resultados (`campusmind eval`)

### 1. Semissupervisionado: encaminhar com poucos rótulos

Acurácia no teste com 2400 pedidos, 8 setores e 30% para teste.

| método | 1% rotulado | 2% | 5% |
|---|---|---|---|
| encoder pré-treinado congelado + regressão logística | 0,435 | 0,601 | 0,741 |
| + ajuste fino contrastivo (SupCon, estilo SetFit) | 0,488 | 0,609 | **0,784** |
| **+ pseudo-rótulos com duas visões (logística e kNN concordam)** | **0,506** | **0,649** | 0,780 |

Média de 2 seeds, cerca de 90 s por rodada em CPU (`experiments/exp3_setfit_semisup.py`).

**O que funcionou e o que não funcionou:**
- *Self-training* e *label spreading* ingênuos **não ajudaram**: o modelo aprende com os próprios erros (tabela
  completa em `campusmind eval` e em `NOTAS.md`).
- O modelo pré-treinado **congelado** não conhece o vocabulário acadêmico. O ajuste fino com poucos rótulos é o que
  ensina esse vocabulário.
- A parte semissupervisionada vale mais quando há **muito poucos rótulos** (1–2%). Com 5% ela já não acrescenta.

### 2. Reforço: quando o fluxo da universidade muda

Na metade do semestre, uma portaria muda dois fluxos: os termos de estágio passam a ser tratados pela coordenação, e o
auxílio da pós passa para o setor de bolsas. O classificador foi treinado antes da mudança.

| últimos 1000 pedidos (média de 3 seeds) | resolvidos no 1º contato |
|---|---|
| classificador fixo | 0,881 |
| bandit LinUCB puro (só "deu certo / não deu") | 0,926 |
| **bandit + o setor que resolveu informa (em 30% dos reencaminhamentos)** | **0,972** |

O bandit começa a quente: no primeiro dia ele se comporta exatamente como o classificador, então **não perde nada
antes da mudança**. Com exploração demais (α=2), ele erra 10% dos pedidos antes da mudança, e por isso α=1 é o padrão.

### 3. Respostas com norma citada

15 perguntas com norma esperada, mais 1 fora do escopo.

| busca | norma certa | abstenção correta |
|---|---|---|
| só densa (modelo pré-treinado) | 0,87 | 1,00 |
| **híbrida (densa + TF-IDF)** | **1,00** | **1,00** |

O conjunto de teste é pequeno (12 normas). Ele serve para detectar regressões, não como benchmark.

## Como rodar

```bash
pip install -e ".[pretrained,app,dev]"
```

```bash
campusmind ask "quero trancar a matrícula e tenho auxílio moradia"
```

```bash
campusmind eval
```

```bash
campusmind --encoder pretrained train --labels 0.02 --out models/setfit
```

```bash
streamlit run app/streamlit_app.py
```

Sem GPU e sem internet, use `--encoder tfidf`: tudo funciona com o fallback TF-IDF.

## Estrutura

```
campusmind/
├── data/synth.py     setores, pedidos com ruído realista, normas e mapa entre setores (fictícios)
├── encoder.py        modelo pré-treinado (sentence-transformers) + fallback TF-IDF/LSA
├── semisup.py        supervisionado, self-training, label spreading, Router com abstenção e aprendizado ativo
├── finetune.py       ajuste fino SupCon (estilo SetFit) + pseudo-rótulos com duas visões
├── bandit.py         LinUCB com início a quente, esquecimento e simulação de mudança de fluxo
├── hub.py            CampusHub: encaminha, avisa setores ligados, cita a norma, recebe retorno
├── eval/             perguntas e avaliação do RAG
└── cli.py            campusmind ask | eval | train
app/streamlit_app.py  atendimento, triagem humana, mapa de setores e normas
experiments/          experimentos reproduzíveis (exp1 a exp4)
```

## Próximos passos

- [ ] Validar com dados reais anonimizados de um setor piloto, com aprovação do comitê de ética
- [ ] Gerar a resposta com um LLM a partir da norma citada, com verificação de que o texto não contradiz a norma
- [ ] Expor o CampusHub como servidor MCP, para que agentes de cada setor consultem o mesmo hub
- [ ] Classificação multirrótulo (um pedido que envolve dois setores ao mesmo tempo)

## Autor

**Sérgio Santana** ([@Sergiorsantana](https://github.com/Sergiorsantana)), doutorando em Ciência da Computação no
CIn/UFPE.

Licença MIT.
