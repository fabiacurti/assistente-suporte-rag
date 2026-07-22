"""
Lógica central de RAG, compartilhada entre a ingestão (ingest.py)
e a interface (app.py).

Fluxo:
  ingestão  -> carregar docs -> chunking -> embeddings -> gravar no ChromaDB
  consulta  -> pergunta -> embedding -> busca por similaridade -> prompt -> LLM
"""

from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader

import config


def get_embeddings():
    """Modelo de embeddings local via Ollama."""
    return OllamaEmbeddings(model=config.EMBEDDING_MODEL)


def get_llm():
    """LLM local via Ollama."""
    return OllamaLLM(model=config.LLM_MODEL, temperature=0.2)


def get_vectorstore():
    """
    Abre (ou cria) a coleção persistida do ChromaDB.
    Não recria embeddings — apenas conecta ao banco já existente.
    """
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=config.PERSIST_DIR,
    )


def load_and_split():
    """Carrega os documentos da pasta e divide em chunks."""
    loader = DirectoryLoader(
        config.DOCS_DIR,
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    return splitter.split_documents(docs)


# --- Prompt: instrui o modelo a responder SÓ com base no contexto ---
PROMPT_TEMPLATE = """Você é o Assistente de Suporte Interno da empresa.
Responda à pergunta do colaborador usando APENAS as informações do contexto abaixo.
Se a resposta não estiver no contexto, diga claramente que não encontrou a
informação nos documentos e sugira abrir um chamado. Não invente dados.
Responda em português do Brasil, de forma objetiva.

Contexto:
{contexto}

Pergunta: {pergunta}

Resposta:"""


def responder(pergunta: str):
    """
    Executa o ciclo RAG completo para uma pergunta e retorna
    a resposta gerada + as fontes utilizadas.
    """
    vectordb = get_vectorstore()

    # 1. Busca por similaridade (retrieval)
    docs = vectordb.similarity_search(pergunta, k=config.TOP_K)

    # 2. Monta o contexto a partir dos chunks recuperados
    contexto = "\n\n---\n\n".join(d.page_content for d in docs)

    # 3. Monta o prompt final e chama o LLM (augmented generation)
    prompt = PROMPT_TEMPLATE.format(contexto=contexto, pergunta=pergunta)
    llm = get_llm()
    resposta = llm.invoke(prompt)

    return resposta, docs
