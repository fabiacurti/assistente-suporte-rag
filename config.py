"""
Configurações centrais do projeto.
Altere aqui para experimentar (é assim que você aprende RAG na prática!).
"""

# --- Modelos (Ollama) ---
# Modelos com licença permissiva (Apache 2.0). Baixe com:
#   ollama pull qwen2.5:7b
#   ollama pull nomic-embed-text
LLM_MODEL = "qwen2.5:7b"
EMBEDDING_MODEL = "nomic-embed-text"

# --- Chunking ---
# Experimente variar estes valores e observe o efeito na qualidade das respostas.
CHUNK_SIZE = 500        # tamanho de cada pedaço (em caracteres)
CHUNK_OVERLAP = 50      # sobreposição entre pedaços (mantém contexto entre eles)

# --- Recuperação (retrieval) ---
TOP_K = 3               # quantos chunks mais parecidos buscar para responder

# --- Caminhos ---
DOCS_DIR = "documentos"
PERSIST_DIR = "chroma_db"
COLLECTION_NAME = "suporte_interno"
