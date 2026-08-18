# Importa o banco de vetores Chroma para busca semântica
from langchain_chroma.vectorstores import Chroma
# Importa o modelo de embedding (Cohere) e o modelo de chat (Nova) do Bedrock
from langchain_aws import BedrockEmbeddings, ChatBedrock
# Carrega variáveis de ambiente do arquivo .env (credenciais AWS)
from dotenv import load_dotenv
# Importa o template de prompt para formatar a pergunta com o contexto
from langchain_core.prompts import ChatPromptTemplate
# SDK AWS para criar o cliente Bedrock com SSL desabilitado (proxy corporativo)
import boto3

load_dotenv()

# Caminho onde o banco de vetores foi salvo pelo criar_db.py
CAMINHO_DB = "db"

# Template do prompt: instrui o modelo a responder com base nos documentos recuperados
prompt_template = """Use apenas as informações abaixo para responder. Se a resposta não estiver nas informações, diga somente "Não sei te dizer isso." sem acrescentar mais nada.

Informações:
{base_conhecimento}

Pergunta: {pergunta}
Resposta:"""

def perguntar():
    # Recebe a pergunta do usuário via terminal
    pergunta = input("Escreva sua pergunta: ")

    # Cria cliente Bedrock com verify=False para contornar proxy corporativo com certificado self-signed
    bedrock_client = boto3.client("bedrock-runtime", region_name="us-east-1", verify=False)

    # Instancia o modelo de embedding — deve ser o mesmo usado para criar o banco
    funcao_embedding = BedrockEmbeddings(model_id="cohere.embed-multilingual-v3", region_name="us-east-1", client=bedrock_client)

    # Carrega o banco de vetores existente do disco
    db = Chroma(persist_directory=CAMINHO_DB, embedding_function=funcao_embedding)

    # Busca os 3 chunks mais similares à pergunta, retornando também o score de relevância
    resultados = db.similarity_search_with_relevance_scores(pergunta, k=3)

    # Se não encontrou nada ou o melhor resultado tem score abaixo de 0.7, encerra
    if len(resultados) == 0 or resultados[0][1] < 0.3:
        print("Não encontrou resposta boa")
        return

    # Extrai apenas o texto de cada chunk recuperado
    textos_resultado = []
    for resultado in resultados:
        texto = resultado[0].page_content
        textos_resultado.append(texto)

    # Junta os chunks com separador para formar o contexto
    base_conhecimento = "\n\n----\n\n".join(textos_resultado)

    # Monta o prompt preenchendo os campos {pergunta} e {base_conhecimento}
    prompt = ChatPromptTemplate.from_template(prompt_template)
    mensagens = prompt.invoke({"pergunta": pergunta, "base_conhecimento": base_conhecimento})

    # Instancia o modelo de linguagem (Amazon Nova Micro — barato, usa Converse API)
    modelo = ChatBedrock(model_id="amazon.nova-micro-v1:0", region_name="us-east-1", client=bedrock_client)

    # Envia o prompt ao modelo e imprime a resposta
    resposta = modelo.invoke(mensagens)
    print(resposta.content)

perguntar()
