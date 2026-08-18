# RAG com AWS Bedrock

Sistema de perguntas e respostas sobre documentos PDF usando Retrieval-Augmented Generation (RAG) com AWS Bedrock.

## Como funciona

1. PDFs são carregados e divididos em chunks
2. Cada chunk é transformado em vetor (embedding) via Cohere no Bedrock
3. Os vetores são salvos no banco Chroma local
4. Na consulta, a pergunta do usuário é comparada aos vetores
5. Os chunks mais relevantes são enviados ao LLM junto com a pergunta
6. O modelo responde com base apenas no conteúdo dos documentos

## Modelos utilizados

| Função | Modelo |
|--------|--------|
| Embedding | `cohere.embed-multilingual-v3` |
| Geração | `amazon.nova-micro-v1:0` |

## Requisitos

```bash
pip install langchain-community langchain-aws langchain-chroma langchain-core python-dotenv boto3
```

## Configuração

Crie um arquivo `.env` na raiz do projeto:

```env
AWS_ACCESS_KEY_ID=sua_chave
AWS_SECRET_ACCESS_KEY=sua_chave_secreta
AWS_SESSION_TOKEN=seu_token_de_sessao
AWS_DEFAULT_REGION=us-east-1
```

> Credenciais temporárias (prefixo `ASIA`) exigem `AWS_SESSION_TOKEN` e expiram em ~1 hora.

## Uso

**1. Criar o banco de vetores** (rodar uma vez ou ao atualizar os PDFs):
```bash
python criar_db.py
```

**2. Fazer perguntas:**
```bash
python main.py
```

## Estrutura

```
rag/
├── base/          # PDFs da base de conhecimento
├── db/            # Banco de vetores Chroma (gerado automaticamente)
├── criar_db.py    # Pipeline de ingestão dos documentos
├── main.py        # Interface de perguntas e respostas
└── .env           # Credenciais AWS (não versionar)
```

## Observações

- O `.env` está no `.gitignore` — nunca versione credenciais
- O threshold de relevância está em `0.3` — ajuste em `main.py` se necessário
- `verify=False` no cliente boto3 contorna proxy corporativo com certificado self-signed


Seguimos esse tutorial adaptando somente a chamada de api para os modelos do bedrock

https://www.youtube.com/watch?v=0M8iO5ykY-E