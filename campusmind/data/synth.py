"""Dados SINTÉTICOS de uma universidade fictícia (nada aqui é dado real de pessoas — LGPD).

- `SECTORS`: setores de graduação, pós-graduação e serviços transversais.
- `generate_requests`: pedidos de alunos/servidores em português informal, com ruído
  (erros de digitação, abreviações, contexto pessoal), rótulo do setor certo e nível.
- `NORMS`: trechos de normas internas fictícias, com identificador citável.
"""
from __future__ import annotations

import random
import unicodedata
from dataclasses import dataclass, field

SECTORS: dict[str, dict] = {
    "registro_grad": {"nome": "Escolaridade / Registro Acadêmico (Graduação)", "nivel": "graduação"},
    "coord_grad": {"nome": "Coordenação de Curso de Graduação", "nivel": "graduação"},
    "estagio": {"nome": "Setor de Estágios", "nivel": "graduação"},
    "assist_estudantil": {"nome": "Assistência Estudantil", "nivel": "transversal"},
    "secretaria_ppg": {"nome": "Secretaria do Programa de Pós-Graduação", "nivel": "pós-graduação"},
    "bolsas_pesquisa": {"nome": "Bolsas de Pesquisa (CAPES/CNPq/FACEPE)", "nivel": "pós-graduação"},
    "biblioteca": {"nome": "Biblioteca Central", "nivel": "transversal"},
    "nti": {"nome": "Núcleo de Tecnologia da Informação", "nivel": "transversal"},
}

# (intenção, setor, nível, frases-modelo). {X} = slots preenchidos aleatoriamente.
_INTENTS: list[tuple[str, str, str, list[str]]] = [
    ("trancamento", "registro_grad", "graduação", [
        "quero trancar a matrícula desse semestre", "como faço trancamento total do curso?",
        "preciso trancar {disc} pq vou reprovar por falta", "qual o prazo pra trancar disciplina?",
        "consigo trancar o período depois do prazo por motivo de saúde?"]),
    ("historico", "registro_grad", "graduação", [
        "preciso do histórico escolar assinado", "como emito declaração de vínculo?",
        "meu histórico tá com nota errada em {disc}", "quero uma declaração de matrícula pra {motivo}"]),
    ("colacao", "registro_grad", "graduação", [
        "quando é a colação de grau?", "como pedir colação de grau especial?",
        "quanto tempo demora pra sair o diploma?", "meu diploma veio com o nome errado"]),
    ("aproveitamento", "coord_grad", "graduação", [
        "quero aproveitar {disc} que fiz em outra universidade", "como pedir dispensa de {disc}?",
        "fiz {disc} em outro curso, dá pra aproveitar?", "equivalência de disciplinas do currículo antigo"]),
    ("quebra_prerequisito", "coord_grad", "graduação", [
        "posso pedir quebra de pré-requisito de {disc}?", "to formando e preciso pagar {disc} sem o pré-requisito",
        "a coordenação libera choque de horário entre {disc} e outra?", "matrícula especial em {disc} fora da grade"]),
    ("tcc_grad", "coord_grad", "graduação", [
        "como cadastro o orientador do meu TCC?", "qual o prazo de entrega do TCC?",
        "posso trocar o orientador do trabalho de conclusão?"]),
    ("estagio_termo", "estagio", "graduação", [
        "preciso assinar o termo de compromisso de estágio", "a empresa pediu o TCE, onde assino?",
        "posso fazer estágio não obrigatório no primeiro período?", "quantas horas por semana posso estagiar?",
        "meu estágio obrigatório precisa de supervisor da empresa?", "aditivo de estágio pra prorrogar o contrato"]),
    ("auxilio", "assist_estudantil", "graduação", [
        "como me inscrevo no auxílio moradia?", "saiu o resultado do auxílio alimentação?",
        "perdi o prazo do edital de assistência estudantil", "quero saber se tenho direito ao restaurante universitário gratuito",
        "auxílio transporte atrasou esse mês", "preciso de apoio psicológico, com quem falo?"]),
    ("auxilio_pos", "assist_estudantil", "pós-graduação", [
        "aluno de mestrado pode receber auxílio moradia?", "sou doutorando sem bolsa, tem algum auxílio?"]),
    ("defesa", "secretaria_ppg", "pós-graduação", [
        "como marco a defesa da dissertação?", "qual o prazo pra qualificação do doutorado?",
        "preciso montar a banca da defesa, qual o formulário?", "a defesa pode ser remota com membro externo?",
        "documentos pra agendar a defesa de tese"]),
    ("deposito", "secretaria_ppg", "pós-graduação", [
        "qual o prazo pra depositar a versão final da dissertação?", "depósito da tese depois da defesa",
        "como emito a ata da defesa?", "preciso da declaração de conclusão do mestrado"]),
    ("prorrogacao", "secretaria_ppg", "pós-graduação", [
        "consigo prorrogar o prazo do mestrado por 6 meses?", "pedido de prorrogação do doutorado",
        "licença maternidade suspende o prazo do doutorado?", "trancamento na pós-graduação, pode?"]),
    ("disciplinas_pos", "secretaria_ppg", "pós-graduação", [
        "quantos créditos preciso no mestrado?", "posso cursar disciplina como aluno especial na pós?",
        "aproveitamento de créditos de outro programa de pós", "estágio docência conta crédito?"]),
    ("bolsa_capes", "bolsas_pesquisa", "pós-graduação", [
        "minha bolsa CAPES não caiu esse mês", "como funciona a bolsa sanduíche no exterior?",
        "posso acumular bolsa CNPq com vínculo empregatício?", "relatório anual da bolsa de doutorado",
        "a bolsa FACEPE foi suspensa, o que faço?", "prazo do edital de bolsa de produtividade"]),
    ("ic", "bolsas_pesquisa", "graduação", [
        "como entro na iniciação científica com bolsa?", "relatório final do PIBIC", "edital de iniciação científica abriu?"]),
    ("emprestimo", "biblioteca", "transversal", [
        "como renovo o empréstimo do livro?", "fiquei com multa na biblioteca", "quantos livros posso pegar emprestado?",
        "nada consta da biblioteca pra colação", "a biblioteca tem acesso ao portal de periódicos de casa?"]),
    ("ficha_catalografica", "biblioteca", "pós-graduação", [
        "como gero a ficha catalográfica da dissertação?", "a biblioteca revisa normas ABNT da tese?",
        "repositório institucional, como publico minha tese?"]),
    ("acesso_sistema", "nti", "transversal", [
        "não consigo entrar no SIGAA", "esqueci a senha do e-mail institucional", "o wifi eduroam não conecta no notebook",
        "minha conta do sistema acadêmico foi bloqueada", "como ativo o e-mail institucional @univ?",
        "VPN pra acessar o laboratório de casa"]),
]

_SLOTS = {
    "disc": ["Cálculo 1", "Álgebra Linear", "Física 2", "Estrutura de Dados", "Microeconomia", "Estatística",
             "Programação 1", "Banco de Dados", "Química Geral", "Redes Neurais"],
    "motivo": ["o estágio", "a bolsa", "o passe livre", "o banco", "o visto"],
}
_PREFIX = ["", "", "", "oi, ", "bom dia! ", "boa tarde, ", "olá, tudo bem? ", "socorro, ", "pessoal, ", "gente, "]
_SUFFIX = ["", "", "", " obrigado", " urgente!!", " me ajudem pfv", " desde já agradeço", " (sou do {lvl})",
           " valeu", " é a terceira vez que pergunto"]
_TYPO = {"que": "q", "porque": "pq", "para": "pra", "você": "vc", "está": "tá", "também": "tbm", "não": "nao"}


@dataclass
class Request:
    rid: int
    text: str
    sector: str
    intent: str
    level: str
    meta: dict = field(default_factory=dict)


def _noise(text: str, rng: random.Random) -> str:
    words = text.split()
    out = []
    for w in words:
        lw = w.lower()
        if lw in _TYPO and rng.random() < 0.5:
            w = _TYPO[lw]
        elif rng.random() < 0.03 and len(w) > 4:  # erro de digitação: troca 2 letras
            i = rng.randrange(len(w) - 1)
            w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
        out.append(w)
    t = " ".join(out)
    if rng.random() < 0.2:
        t = "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c))  # sem acentos
    if rng.random() < 0.15:
        t = t.lower()
    return t


def generate_requests(n: int = 2400, seed: int = 0) -> list[Request]:
    rng = random.Random(seed)
    reqs = []
    for i in range(n):
        intent, sector, level, temps = _INTENTS[rng.randrange(len(_INTENTS))]
        t = rng.choice(temps)
        for k, vals in _SLOTS.items():
            t = t.replace("{" + k + "}", rng.choice(vals))
        lvl = {"graduação": "graduação", "pós-graduação": rng.choice(["mestrado", "doutorado"]),
               "transversal": rng.choice(["graduação", "mestrado", "doutorado"])}[level]
        t = rng.choice(_PREFIX) + t + rng.choice(_SUFFIX).replace("{lvl}", lvl)
        reqs.append(Request(i, _noise(t, rng), sector, intent, level, {"perfil": lvl}))
    return reqs


# ------------------------------------------------------------------ normas (fictícias)
@dataclass
class Norm:
    doc_id: str
    title: str
    text: str
    sector: str


NORMS: list[Norm] = [
    Norm("RG-Grad Art. 42", "Trancamento de matrícula",
         "O trancamento total de matrícula pode ser solicitado até a 8ª semana do período letivo, limitado a "
         "quatro períodos ao longo do curso. Fora do prazo, apenas por motivo de saúde comprovado por atestado.",
         "registro_grad"),
    Norm("RG-Grad Art. 43", "Trancamento de disciplina",
         "O trancamento de disciplina isolada é permitido até a 6ª semana do período, desde que o aluno "
         "permaneça matriculado em ao menos 12 créditos, salvo concluintes.", "registro_grad"),
    Norm("RG-Grad Art. 57", "Aproveitamento de estudos",
         "O aproveitamento de disciplina cursada em outra instituição exige carga horária de no mínimo 75% e "
         "conteúdo programático equivalente, analisados pela Coordenação do Curso.", "coord_grad"),
    Norm("RG-Grad Art. 61", "Quebra de pré-requisito",
         "A quebra de pré-requisito é excepcional, restrita a prováveis concluintes, e depende de parecer do "
         "Colegiado do Curso.", "coord_grad"),
    Norm("Res. Estágios Art. 9", "Jornada de estágio",
         "A jornada de estágio não pode ultrapassar 6 horas diárias e 30 horas semanais, conforme a Lei nº "
         "11.788/2008. O Termo de Compromisso deve ser assinado antes do início das atividades.", "estagio"),
    Norm("Edital PRAE 2026 item 4", "Auxílio moradia",
         "O auxílio moradia destina-se a estudantes de graduação em vulnerabilidade socioeconômica, com renda "
         "per capita de até 1,5 salário mínimo. Pós-graduandos sem bolsa podem concorrer na cota de 10% das vagas.",
         "assist_estudantil"),
    Norm("RG-PPG Art. 33", "Prazos do mestrado e doutorado",
         "O prazo máximo é de 24 meses para o mestrado e 48 meses para o doutorado, prorrogável uma vez por até "
         "6 meses mediante aprovação do Colegiado do Programa. Licença maternidade suspende a contagem do prazo.",
         "secretaria_ppg"),
    Norm("RG-PPG Art. 41", "Banca de defesa",
         "A banca de mestrado tem no mínimo 3 membros, sendo ao menos 1 externo ao Programa; a de doutorado tem "
         "no mínimo 5 membros, com ao menos 2 externos. É permitida participação remota de membros.",
         "secretaria_ppg"),
    Norm("RG-PPG Art. 47", "Depósito da versão final",
         "A versão final da dissertação ou tese deve ser depositada em até 60 dias após a defesa, com a ficha "
         "catalográfica emitida pela Biblioteca, como condição para a emissão do diploma.", "secretaria_ppg"),
    Norm("Port. Bolsas Art. 12", "Acúmulo de bolsa",
         "O bolsista CAPES ou CNPq pode acumular a bolsa com vínculo empregatício apenas se a atividade for "
         "relacionada à área de pesquisa e houver anuência do orientador e do Programa.", "bolsas_pesquisa"),
    Norm("Reg. Biblioteca Art. 8", "Empréstimo",
         "Alunos de graduação podem emprestar até 5 obras por 14 dias; alunos de pós-graduação, até 10 obras por "
         "28 dias. O atraso gera suspensão de 1 dia por obra e por dia de atraso.", "biblioteca"),
    Norm("Pol. NTI item 3", "Contas institucionais",
         "A conta institucional é criada automaticamente após a matrícula; a redefinição de senha é feita pelo "
         "portal de autoatendimento com o CPF e o e-mail cadastrado.", "nti"),
]

# Ligações entre setores: quando um pedido chega ao setor A, quais setores PRECISAM saber e por quê.
CROSS_LINKS: dict[str, list[tuple[str, str]]] = {
    "trancamento": [("assist_estudantil", "trancamento pode suspender auxílios estudantis"),
                    ("bolsas_pesquisa", "bolsistas de IC perdem a bolsa ao trancar")],
    "colacao": [("biblioteca", "colação exige 'nada consta' da biblioteca")],
    "estagio_termo": [("coord_grad", "estágio obrigatório precisa do professor orientador do curso")],
    "deposito": [("biblioteca", "depósito exige ficha catalográfica"),
                 ("bolsas_pesquisa", "fim do curso encerra a bolsa e exige relatório final")],
    "prorrogacao": [("bolsas_pesquisa", "a bolsa NÃO é prorrogada automaticamente com o prazo do curso")],
    "defesa": [("bolsas_pesquisa", "a defesa marca o fim do pagamento da bolsa")],
    "auxilio_pos": [("bolsas_pesquisa", "verificar se o pós-graduando já tem bolsa (acúmulo)")],
    "ficha_catalografica": [("secretaria_ppg", "ficha é pré-requisito do depósito da versão final")],
}
