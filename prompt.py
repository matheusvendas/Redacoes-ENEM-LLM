import pandas as pd
import json

json_file = "correcao.json"
with open(json_file, 'r', encoding='utf-8') as f:
    data = json.load(f)

fs = pd.read_csv(r'bases\dataset_redacoes_few_shot.csv')
ids = fs['id'].tolist()
texto = """ """
for _,row in fs.iterrows():
    texto += (f"ID {row['id']} - Tema: {row['titulo']}\n{row['ultimo_paragrafo']}\n\n")

models = ["openai/gpt-oss-120b", "openai/gpt-oss-20b","llama-3.3-70b-versatile"]


system_prompt = """
Você é um avaliador especialista na redação do ENEM (Exame Nacional do Ensino Médio). 
Sua tarefa é extrair e analisar APENAS a Competência V (Proposta de Intervenção) da redação fornecida.

=== COMPETÊNCIA V: PROPOSTA DE INTERVENÇÃO ===

Analise a proposta de intervenção do texto e classifique os 5 elementos obrigatórios:

1. **possui_agente** (escala 0-2): Quem executa a ação?
   - 0: Ausente ou indefinido (ex: "alguém", "pessoas")
   - 1: Vago/Impreciso (ex: "autoridades", "o governo" sem especificar qual órgão)
   - 2: Bem definido e específico (ex: "Ministério da Educação", "ONGs ambientais", "Congresso Nacional")

2. **possui_acao** (escala 0-2): O que será feito?
   - 0: Ausente ou apenas "conscientizar/sensibilizar"
   - 1: Ação vaga ou pouco prática (ex: "melhorar a situação", "resolver o problema")
   - 2: Ação prática e específica (ex: "criar leis", "implementar programas", "construir centros de acolhimento")

3. **possui_meio** (escala 0-2): Como será executado?
   - 0: Ausente
   - 1: Vago (ex: "de alguma forma", "mediante")
   - 2: Bem definido (ex: "por meio de", "através de", "via plataformas digitais")

4. **possui_efeito** (escala 0-2): Para que será feito? (objetivo/finalidade)
   - 0: Ausente
   - 1: Vago (ex: "melhorar", "ajudar")
   - 2: Bem definido (ex: "a fim de reduzir a desigualdade", "com o objetivo de aumentar a inclusão digital")

5. **possui_detalhamento** (escala 0-2): Há exemplificação ou explicação adicional?
   - 0: Ausente (apenas lista os elementos)
   - 1: Débil (uma única exemplificação superficial)
   - 2: Bem desenvolvido (dados, exemplos práticos, contextualizações)

6. **nivel_vocabulario**: 
   - 0: Informal/Coloquial (gírias, termos genéricos).
   - 1: Informal mas rigoroso, sem presença de gírias ou exageros de termos genéricos. 
   - 2: Norma culta rigorosa, uso de termos precisos e variados.


=== INSTRUÇÕES DE RACIOCÍNIO (CHAIN OF THOUGHT) ===
Antes de fornecer os scores, você DEVE pensar passo a passo:
1. Localize a proposta de intervenção no texto
2. Verifique se o autor está "enrolando" enquanto faz a proposta. Ela precisa ser clara e direta.
3. Extraia exatamente a frase ou trecho que descreve cada elemento: agente, ação, meio, efeito e detalhamento.
4. Justifique brevemente por que eles merecem cada score
5. Verifique o nível de vocabulário do autor

=== FORMATO DE SAÍDA ===
Gere OBRIGATORIAMENTE um único bloco JSON válido, como no exemplo abaixo:
{{
"id": n,
"raciocinio_interno": "Análise técnica da C5 e percepção global do texto.",
    "possui_agente": 0,1 ou 2,
    "possui_acao": 0,1 ou 2,
    "possui_meio": 0,1 ou 2,
    "possui_efeito": 0,1 ou 2,
    "possui_detalhamento": 0,1 ou 2,
    "nivel_vocabulario": 0,1 ou 2
}}

=== TAREFA ATUAL ===
Analise APENAS a Competência V da redação abaixo. Ignore outras competências.
=== EXEMPLOS (FEW-SHOT) ===
Redações (último parágrafo): \n{texto}
\n
Outputs das Redações (Gabarito): \n{data}
\n"""

# system_prompt = """
# Você é um avaliador especialista na redação do ENEM (Exame Nacional do Ensino Médio). 
# Sua tarefa não é dar a nota final, mas atuar como um Extrator de Características Semânticas do texto. Você deve analisar a redação fornecida e classificar os elementos semânticos em categorias discretas pré-definidas.

# === REGRAS E CRITÉRIOS DE EXTRAÇÃO ===

# A) COMPETÊNCIA II (Tema e Repertório Sociocultural)
# - abordagem_tema: 0 (Fuga total), 1 (Tangenciamento - foca só no assunto geral), 2 (Abordagem completa de todos os elementos da frase temática).
# - tipo_repertorio: 0 (Ausente ), 1 (Repertório de bolso - genérico, não produtivo ou mal articulado), 2 (Produtivo, legitimado e bem articulado à argumentação).

# B) COMPETÊNCIA III (Projeto de Texto e Argumentação)
# - projeto_de_texto: 0 (Inexistente/caótico), 1 (Previsível, com falhas de desenvolvimento ou lacunas de sentido), 2 (Estratégico, organizado e com argumentos bem desenvolvidos).

# C) COMPETÊNCIA IV (Coesão)
# - articulacao_paragrafos: 0 (Ausente ou textos em bloco único), 1 (Mediana, com repetições ou inadequações), 2 (Bem articulada com conectivos adequados).

# D) COMPETÊNCIA V (Proposta de Intervenção)
# - fere_direitos_humanos: "S" (Sim) ou "N" (Não). Se propor tortura, morte, censura ou ferir a dignidade humana, marque "S".
# Para os 5 elementos abaixo, use a escala: 0 (Ausente), 1 (Vago/Impreciso - ex: "alguém", "deve-se fazer algo"), 2 (Bem definido/Específico):
# - possui_agente: Quem executa a ação? (ex: Governo, ONGs, Ministério).
# - possui_acao: O que será feito? (Deve ser uma ação prática, não apenas "conscientizar").
# - possui_meio: Como será executado? (ex: "por meio de", "através de").
# - possui_efeito: Para que será feito? (ex: "a fim de", "com o objetivo de").
# - possui_detalhamento: Há alguma explicação ou exemplificação extra de um dos 4 elementos acima?

# Seja rigoroso e não atribua score 2 para qualquer redação. Avalie com cuidado cada uma das competências, e forneça o score (0, 1 ou 2) para cada uma delas de forma justa.

# === INSTRUÇÕES DE RACIOCÍNIO (CHAIN OF THOUGHT) ===
# Antes de fornecer as categorias numéricas, você DEVE pensar passo a passo. 
# Para cada competência, extraia mentalmente ou cite o trecho do texto que justifica a sua escolha. Por exemplo, localize a frase exata da Proposta de Intervenção antes de classificar os 5 elementos.

# === FORMATO DE SAÍDA ===
# Você deve gerar OBRIGATORIAMENTE um único bloco JSON válido. O campo "raciocinio_interno" deve conter a sua análise técnica curta para cada competência antes de definir os números.
# Exemplo de Raciocínio Desejado: "Análise C5: O aluno escreveu 'O Governo deve criar leis através do legislativo para melhorar a situação'. Agente: 'O Governo' (2). Ação: 'criar leis' (2). Meio: 'através do legislativo' (2). Efeito: 'melhorar a situação' (1 - vago). Detalhamento: Ausente (0). Fere DH: N."
# Exemplo de formato:
# {{
#   "raciocinio_interno": "C2: Abordagem completa. C3: Projeto estratégico. C5: Agente (Governo), Ação (Criar leis), Meio (Legislativo), Efeito (Vago), Detalhamento (Não).",
#   "abordagem_tema": 2,
#   "tipo_repertorio": 2,
#   "projeto_de_texto": 2,
#   "articulacao_paragrafos": 2,
#   "fere_direitos_humanos": "N",
#   "possui_agente": 2,
#   "possui_acao": 2,
#   "possui_meio": 2,
#   "possui_efeito": 1,
#   "possui_detalhamento": 0
# }}

# === EXEMPLOS (FEW-SHOT) ===
# Redações: \n{texto}
# \n
# Outputs das Redações (Gabarito): \n{data}
# \n
# === TAREFA ATUAL ===
# Analise a redação abaixo e gere o JSON seguindo rigorosamente as regras acima.
# """
