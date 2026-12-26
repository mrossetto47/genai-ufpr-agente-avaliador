# Agente Avaliador de Sentimentos — LangChain | UFPR

Projeto didático da disciplina **Agentes de IA**, da pós-graduação em Inteligência Artificial Generativa da **Universidade Federal do Paraná (UFPR)**.

O programa consulta uma API pública de avaliações de produtos e utiliza uma **chain do LangChain** para classificar cada comentário como **POSITIVA** ou **NEGATIVA**, além de apresentar um resumo quantitativo.

## Origem e créditos

Desenvolvido com base no exercício e no repositório disponibilizados pelo **Prof. Vinícius Fülber Garcia**:

- [Projeto-base do professor](https://github.com/fulbergarciaufpr/GenAI-LangChain-AgenteAvaliador)
- [API de avaliações utilizada no exercício](https://apis.codante.io/api/reviews-api/reviews)

As adaptações deste repositório incluem tratamento básico de erros HTTP, organização do prompt, integração com Groq, composição da chain, classificação em lote, validação básica de rótulos e comentários didáticos.

## Funcionamento

```text
API de avaliações
       |
       v
requests: GET + resposta JSON
       |
       v
Lista de textos das avaliações
       |
       v
ChatPromptTemplate (system + human)
       |
       v
ChatGroq (openai/gpt-oss-20b)
       |
       v
StrOutputParser
       |
       v
Rótulos POSITIVA / NEGATIVA + resumo
```

A expressão central da chain é:

```python
chain = prompt | llm | output_parser
```

**Observação:** neste projeto, “agente” segue o nome do exercício. Tecnicamente, a implementação é uma *chain* sequencial de classificação, sem seleção autônoma de ferramentas ou ações.

## Pré-requisitos

- Python 3.11 (versão utilizada no desenvolvimento: 3.11.18);
- Acesso à internet (API de avaliações e API da Groq);
- Uma chave de API da [Groq](https://console.groq.com/keys);
- Opcional: Conda para isolar o ambiente.

## Instalação e execução (Windows / PowerShell)

No diretório do repositório:

```powershell
conda create -n agentes-ufpr python=3.11 -y
conda activate agentes-ufpr
python -m pip install -r requirements.txt
```

Caso prefira `venv` em vez de Conda, crie e ative um ambiente virtual e execute o mesmo comando de instalação.

Crie um arquivo **`.env`** na raiz do projeto com o conteúdo abaixo, substituindo o marcador por uma chave válida:

```dotenv
GROQ_API_KEY=sua_chave_aqui
```

**Nunca publique a chave.** O `.gitignore` do projeto exclui `.env` do versionamento. Se uma chave for exposta, revogue-a e gere outra.

Execute:

```powershell
python agente_avaliacoes.py
```

O programa imprimirá as avaliações obtidas, uma inspeção do prompt, um teste da chain, as classificações individuais e o total de avaliações positivas e negativas. Na implementação atual, a avaliação de teste também é classificada novamente durante o processamento de toda a lista.

## Exemplo de resultado observado

Na execução documentada em **26/12/2026**, a API retornou dez avaliações e o modelo produziu:

```text
Avaliação 1: POSITIVA
Avaliação 2: POSITIVA
Avaliação 3: POSITIVA
Avaliação 4: POSITIVA
Avaliação 5: NEGATIVA
Avaliação 6: POSITIVA
Avaliação 7: POSITIVA
Avaliação 8: NEGATIVA
Avaliação 9: POSITIVA
Avaliação 10: NEGATIVA

Total analisado: 10
Positivas: 7
Negativas: 3
```

Este é um **resultado de teste**, não uma garantia de resultados futuros: os dados da API, a disponibilidade do modelo e as respostas da LLM podem mudar. Os percentuais não são medida de acurácia; não foi montado um conjunto de rótulos de referência (*ground truth*).

## Estrutura do código

- **Bloco 1:** requisição HTTP e extração do campo `description`;
- **Bloco 2:** criação e teste do `ChatPromptTemplate`;
- **Bloco 3:** leitura de `GROQ_API_KEY` e configuração do `ChatGroq`;
- **Bloco 4:** composição da chain e primeira inferência;
- **Bloco 5:** classificação das avaliações e contabilização dos rótulos.

## Limitações e possibilidades de evolução

A classificação é **binária**, inclusive para opiniões mistas. O código avisa quando uma resposta não corresponde a `POSITIVA` ou `NEGATIVA`, mas ainda não a corrige automaticamente. A implementação também não inclui tratamento específico para falhas da API da Groq ou limites de requisição.

Melhorias futuras: eliminar a inferência duplicada de teste, registrar resultados em arquivo, validar de forma estruturada os rótulos e implementar o desafio opcional de criar chains para responder aos comentários.

## Referência da entrega

O requisito principal do exercício, apresentado na **Aula 02, slide 46**, é integrar prompt, modelo e parser em uma chain que classifique as avaliações. A implementação utiliza o provedor Groq. O desafio de gerar respostas aos comentários é opcional (*Indo além*).
