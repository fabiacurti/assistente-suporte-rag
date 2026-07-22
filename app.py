"""
Interface web do Assistente de Suporte Interno (fase online do RAG).

Rode com:
    streamlit run app.py

Pré-requisito: ter rodado `python ingest.py` antes.
"""

from pathlib import Path

import streamlit as st

import config
from rag import responder

st.set_page_config(page_title="Assistente de Suporte Interno", page_icon="🤖")

st.title("🤖 Assistente de Suporte Interno")
st.caption(
    "RAG local com Ollama + ChromaDB. Pergunte sobre RH, TI e benefícios "
    "com base nos documentos da empresa."
)

# Aviso caso o banco vetorial ainda não tenha sido criado.
if not Path(config.PERSIST_DIR).exists():
    st.warning(
        "O banco vetorial ainda não existe. "
        "Rode `python ingest.py` no terminal antes de usar o assistente."
    )
    st.stop()

# Sugestões de perguntas para facilitar o teste.
with st.expander("💡 Exemplos de perguntas"):
    st.markdown(
        "- Como solicito reembolso de despesas?\n"
        "- Posso dividir minhas férias?\n"
        "- Esqueci minha senha, o que faço?\n"
        "- Como funciona o vale-refeição?\n"
        "- Preciso de VPN para trabalhar de casa?"
    )

pergunta = st.text_input("Sua pergunta:", placeholder="Digite sua dúvida aqui...")

if st.button("Perguntar", type="primary") and pergunta:
    with st.spinner("Buscando nos documentos e gerando resposta..."):
        resposta, fontes = responder(pergunta)

    st.subheader("Resposta")
    st.write(resposta)

    st.subheader("📚 Fontes consultadas")
    for i, doc in enumerate(fontes, 1):
        origem = doc.metadata.get("source", "desconhecida")
        with st.expander(f"Fonte {i}: {origem}"):
            st.text(doc.page_content)

st.divider()
st.caption(
    f"Modelo: {config.LLM_MODEL} · Embeddings: {config.EMBEDDING_MODEL} · "
    f"top_k={config.TOP_K} · chunk_size={config.CHUNK_SIZE}"
)
