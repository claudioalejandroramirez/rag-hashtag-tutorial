# Carrega PDFs de um diretório
from langchain_community.document_loaders import PyPDFDirectoryLoader
# Divide documentos em chunks menores para embedding
from langchain_text_splitters import RecursiveCharacterTextSplitter
# Banco de vetores local baseado em SQLite
from langchain_chroma.vectorstores import Chroma
# Modelo de embedding do Bedrock (Cohere multilingual)
from langchain_aws import BedrockEmbeddings
# Carrega variáveis do .env (credenciais AWS)
from dotenv import load_dotenv
# SDK AWS para criar cliente com SSL desabilitado (proxy corporativo)
import boto3

load_dotenv()

# Pasta onde estão os PDFs da base de conhecimento
PASTA_BASE = "base"

def criar_db():
    # Orquestra as 3 etapas: carregar → dividir → vetorizar
    documentos = carregar_documentos()
    chunks = dividir_chunks(documentos)
    vetorizar_chunks(chunks)


def carregar_documentos():
    # Lê todos os PDFs da pasta base/
    carregador = PyPDFDirectoryLoader(PASTA_BASE, glob="*.pdf")
    documentos = carregador.load()
    return documentos

def dividir_chunks(documentos):
    # Divide cada documento em pedaços de 2000 caracteres com 500 de sobreposição
    # A sobreposição evita perder contexto nas bordas dos chunks
    separador_documentos = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=500,
        length_function=len,
        add_start_index=True
    )
    chunks = separador_documentos.split_documents(documentos)
    print(len(chunks))
    return chunks

def vetorizar_chunks(chunks):
    # Cria cliente Bedrock com verify=False para contornar proxy corporativo
    bedrock_client = boto3.client(
        "bedrock-runtime",
        region_name="us-east-1",
        verify=False
    )
    # Modelo de embedding multilingual — converte texto em vetores numéricos
    embedding = BedrockEmbeddings(
        model_id="cohere.embed-multilingual-v3",
        region_name="us-east-1",
        client=bedrock_client
    )
    # Gera os embeddings de todos os chunks e salva no banco db/
    db = Chroma.from_documents(chunks, embedding, persist_directory="db")

criar_db()
