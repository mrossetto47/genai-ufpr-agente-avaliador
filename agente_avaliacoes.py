
"""
Projeto: Agente Avaliador de Sentimentos
Disciplina: Agentes de IA — Pós-graduação em GenAI/UFPR
Professor: Vinícius Fülber Garcia

Código desenvolvido a partir do projeto-base disponibilizado pelo professor:
https://github.com/fulbergarciaufpr/GenAI-LangChain-AgenteAvaliador

O bloco inicial de consulta à API foi adaptado para incluir:
- Tratamento básico de erros HTTP;
- Simplificação da conversão JSON;
- Mensagens de diagnóstico;
- Comentários explicativos.
"""

# ============================================================
# BLOCO 1 — OBTENÇÃO DAS AVALIAÇÕES
# Baseado no código fornecido pelo professor.
# ============================================================

import requests

# Endereço da API que disponibiliza as avaliações de produtos.
# Uma API permite que programas troquem informações por meio
# de interfaces e protocolos definidos.
URL_AVALIACOES = "https://apis.codante.io/api/reviews-api/reviews"

# Realiza uma requisição HTTP do tipo GET.
# O timeout evita que a aplicação espere indefinidamente.
resposta = requests.get(URL_AVALIACOES, timeout=15)

# Verifica o status HTTP da resposta.
# Se ocorrer um erro (por exemplo, 404 ou 500), uma exceção
# será lançada, em vez de prosseguir com dados inválidos.
resposta.raise_for_status()

# Converte a resposta JSON em estruturas de dados Python.
# Neste caso, esperamos um dicionário contendo a chave "data".
dados = resposta.json()

# Inicializa uma lista vazia para armazenar somente os textos
# das avaliações, sem os demais campos retornados pela API.
list_review = []

# Percorre os registros presentes na chave "data".
# Cada registro é um dicionário com informações de uma avaliação.
for review in dados["data"]:

    # Extrai o campo "description" e o adiciona à lista.
    list_review.append(review["description"])

# Exibe a quantidade de avaliações obtidas.
print(f"\nTotal de avaliações: {len(list_review)}")

# Enumera as avaliações para facilitar a inspeção dos dados.
# O parâmetro start=1 faz a numeração começar em 1, e não em 0.
for i, avaliacao in enumerate(list_review, start=1):
    print(f"\nAvaliação {i}: {avaliacao}")


# ============================================================
# BLOCO 2 — CONSTRUÇÃO DO PROMPT COM LANGCHAIN
# Implementação baseada nos conceitos da Aula 02.
# ============================================================

from langchain_core.prompts import ChatPromptTemplate

# O ChatPromptTemplate permite criar modelos reutilizáveis
# de mensagens, com instruções fixas e campos variáveis.
#
# Neste projeto, utilizamos dois tipos de mensagem:
#
# system: define a tarefa e as regras de comportamento da LLM.
# human: contém a avaliação que deverá ser classificada.

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Você é um especialista em análise de sentimentos "
        "de avaliações de produtos. "
        "Sua tarefa é classificar cada avaliação como "
        "POSITIVA ou NEGATIVA. "
        "Considere o sentimento predominante do comentário, "
        "mesmo quando houver elogios e críticas simultaneamente. "
        "Responda exclusivamente com uma das palavras: "
        "POSITIVA ou NEGATIVA."
    ),
    (
        "human",
        "{avaliacao}"
    )
])

# ============================================================
# TESTE DO PROMPT — SEM CHAMAR A LLM
# ============================================================

# Seleciona a quinta avaliação recebida da API.
# O índice 4 corresponde ao quinto elemento da lista Python.
avaliacao_teste = list_review[4]

# Substitui a variável {avaliacao} pelo texto selecionado.
# O método invoke() aqui executa apenas a formatação do prompt.
prompt_formatado = prompt.invoke({
    "avaliacao": avaliacao_teste
})

# Exibe as mensagens produzidas pelo template.
print("\n========== TESTE DO PROMPT ==========")
print(prompt_formatado)


# ============================================================
# BLOCO 3 — CONFIGURAÇÃO DO MODELO DE LINGUAGEM
# Integração com o provedor Groq, conforme a Aula 01.
# ============================================================

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Carrega as variáveis definidas no arquivo .env.
# Isso permite utilizar a chave de API sem escrevê-la
# diretamente no código-fonte.
load_dotenv()

# Recupera a chave de API das variáveis de ambiente.
api_key = os.getenv("GROQ_API_KEY")

# Verifica se a chave foi encontrada.
# Caso contrário, interrompe a execução com uma mensagem clara.
if not api_key:
    raise ValueError(
        "Chave GROQ_API_KEY não encontrada. "
        "Verifique o arquivo .env."
    )

# Instancia o modelo de linguagem.
# A temperatura baixa favorece respostas mais consistentes
# em tarefas de classificação.

""" Modelo descontinuado, substituído pelo gpt-oss-20b, conforme documentação atualizada do Groq.
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    api_key=api_key
)
"""
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    api_key=api_key
)

print("\nModelo de linguagem configurado com sucesso.")


# ============================================================
# BLOCO 4 — CONSTRUÇÃO E EXECUÇÃO DA PRIMEIRA CHAIN
# Baseado nos conceitos de composição apresentados na Aula 02.
# ============================================================

from langchain_core.output_parsers import StrOutputParser

# O StrOutputParser extrai o conteúdo textual da resposta
# produzida pela LLM, retornando uma string Python.
#
# Sem o parser, a resposta de uma LLM conversacional normalmente
# seria um objeto AIMessage, contendo o texto e metadados.
output_parser = StrOutputParser()

# Constrói a chain, conectando os três componentes.
#
# O operador | estabelece a sequência de execução:
# 1. O prompt organiza as mensagens.
# 2. A LLM processa as mensagens e produz uma resposta.
# 3. O parser extrai o conteúdo textual dessa resposta.
#
# Nesta linha, apenas construímos a cadeia de processamento.
# A LLM ainda não é chamada.
chain = prompt | llm | output_parser

# ============================================================
# TESTE DA CHAIN — CLASSIFICAÇÃO DE UMA AVALIAÇÃO
# ============================================================

# Reutilizamos a avaliação selecionada no Bloco 2.
# Inicialmente, testaremos apenas uma avaliação para verificar
# o funcionamento da integração sem realizar várias requisições.
print("\n========== TESTE DA CHAIN ==========")

print(f"\nAvaliação analisada:\n{avaliacao_teste}")

# Executa a cadeia completa com o método invoke().
#
# O dicionário associa o parâmetro "avaliacao", definido
# no ChatPromptTemplate, ao texto selecionado.
#
# Diferentemente do teste do Bloco 2, esta chamada envia
# uma requisição real à API do provedor Groq.
classificacao = chain.invoke({
    "avaliacao": avaliacao_teste
})


# Exibe a classificação produzida pela LLM.
print(f"\nClassificação da LLM: {classificacao}")

# Mostra a classe concreta do objeto recebido.
print(f"Tipo retornado: {type(classificacao)}")

# Verifica se o objeto pode ser tratado como uma string.
print(f"É uma string? {isinstance(classificacao, str)}")

# Converte explicitamente para uma string Python comum.
classificacao = str(classificacao).strip()

# Confirma o tipo após a normalização.
print(f"Classificação normalizada: {classificacao}")
print(f"Tipo normalizado: {type(classificacao)}")


# ============================================================
# BLOCO 5 — CLASSIFICAÇÃO DE TODAS AS AVALIAÇÕES
# Aplicação da chain sobre a lista obtida no Bloco 1.
# ============================================================

# Armazena os resultados das classificações.
# Cada elemento será um dicionário com o texto original,
# a classificação e o número da avaliação.
resultados = []

print("\n========== CLASSIFICAÇÃO DAS AVALIAÇÕES ==========")

# Percorre as avaliações obtidas da API.
# enumerate(..., start=1) cria uma numeração amigável.
for numero, avaliacao in enumerate(list_review, start=1):

    # Envia a avaliação para a chain.
    # Cada iteração realiza uma chamada à API da Groq.
    resposta_llm = chain.invoke({
        "avaliacao": avaliacao
    })

    # Converte a resposta em string e remove espaços extras.
    # upper() padroniza o texto para letras maiúsculas.
    classificacao = str(resposta_llm).strip().upper()

    # Verifica se a resposta pertence às duas classes
    # previstas na especificação do exercício.
    if classificacao not in ("POSITIVA", "NEGATIVA"):
        print(
            f"AVISO: classificação inesperada "
            f"na avaliação {numero}: {classificacao}"
        )

    # Registra o resultado para uso nas próximas etapas.
    resultados.append({
        "numero": numero,
        "avaliacao": avaliacao,
        "classificacao": classificacao
    })

    # Apresenta o resultado da avaliação atual.
    print(f"Avaliação {numero}: {classificacao}")

# ============================================================
# RESUMO DAS CLASSIFICAÇÕES
# ============================================================

# Conta quantas avaliações receberam cada classificação.
total_positivas = sum(
    1 for resultado in resultados
    if resultado["classificacao"] == "POSITIVA"
)

total_negativas = sum(
    1 for resultado in resultados
    if resultado["classificacao"] == "NEGATIVA"
)

print("\n========== RESUMO ==========")
print(f"Total analisado: {len(resultados)}")
print(f"Positivas: {total_positivas}")
print(f"Negativas: {total_negativas}")
