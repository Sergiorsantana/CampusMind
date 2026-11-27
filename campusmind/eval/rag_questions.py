"""Perguntas de avaliação do RAG: (pergunta, doc_id esperado ou None = deve se abster)."""
RAG_QUESTIONS: list[tuple[str, str | None]] = [
    ("até quando posso trancar a matrícula do semestre?", "RG-Grad Art. 42"),
    ("perdi o prazo do trancamento, mas estou doente. ainda dá?", "RG-Grad Art. 42"),
    ("posso trancar só uma disciplina e ficar com 10 créditos?", "RG-Grad Art. 43"),
    ("quanto de carga horária precisa pra aproveitar disciplina de outra faculdade?", "RG-Grad Art. 57"),
    ("quem decide a quebra de pré-requisito?", "RG-Grad Art. 61"),
    ("quantas horas por semana posso fazer de estágio?", "Res. Estágios Art. 9"),
    ("qual a renda máxima pra ter auxílio moradia?", "Edital PRAE 2026 item 4"),
    ("aluno de doutorado sem bolsa pode pedir auxílio moradia?", "Edital PRAE 2026 item 4"),
    ("qual o prazo máximo do mestrado?", "RG-PPG Art. 33"),
    ("licença maternidade conta no prazo do doutorado?", "RG-PPG Art. 33"),
    ("quantos membros externos precisa na banca de doutorado?", "RG-PPG Art. 41"),
    ("em quantos dias depois da defesa preciso depositar a dissertação?", "RG-PPG Art. 47"),
    ("posso trabalhar e continuar com a bolsa CNPq?", "Port. Bolsas Art. 12"),
    ("quantos livros o aluno de pós pode pegar na biblioteca?", "Reg. Biblioteca Art. 8"),
    ("como redefino a senha da conta institucional?", "Pol. NTI item 3"),
    ("qual o cardápio do restaurante universitário amanhã?", None),
]
