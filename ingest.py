"""
Ingestão (fase offline do RAG).

Lê os documentos da pasta `documentos/`, divide em chunks, gera embeddings
e grava tudo no ChromaDB persistido em disco.

Rode UMA vez antes de usar o app:
    python ingest.py

Rode de novo sempre que adicionar/alterar documentos ou mudar o chunking.
"""

import shutil
from pathlib import Path

from langchain_chroma import Chroma

import config
from rag import load_and_split, get_embeddings


def main():
    # Zera o banco anterior para evitar duplicatas ao reprocessar.
    persist_path = Path(config.PERSIST_DIR)
    if persist_path.exists():
        print(f"Removendo banco anterior em '{config.PERSIST_DIR}'...")
        shutil.rmtree(persist_path)

    print("Carregando e dividindo documentos...")
    chunks = load_and_split()
    print(f"  -> {len(chunks)} chunks gerados.")

    print(f"Gerando embeddings com '{config.EMBEDDING_MODEL}' e gravando no ChromaDB...")
    Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        collection_name=config.COLLECTION_NAME,
        persist_directory=config.PERSIST_DIR,
    )

    print(f"\nPronto! Banco vetorial criado em '{config.PERSIST_DIR}'.")
    print("Agora rode:  streamlit run app.py")


if __name__ == "__main__":
    main()
