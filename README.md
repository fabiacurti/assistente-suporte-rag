# 🤖 Assistente de Suporte Interno — RAG Local

Projeto de estudo de **IA generativa** com **RAG** (Retrieval-Augmented
Generation) e **banco vetorial**, rodando 100% **local** e usando apenas
componentes com **licença permissiva** (MIT / Apache 2.0).

Cenário fictício: uma empresa tem documentos de RH, TI e benefícios.
Os colaboradores fazem perguntas em linguagem natural e o assistente
responde com base **apenas** nesses documentos, citando as fontes.

---

## 🧱 Stack (tudo gratuito e sem licença restritiva)

| Componente        | Ferramenta                         | Licença     |
|-------------------|------------------------------------|-------------|
| Runtime do LLM    | Ollama                             | MIT         |
| LLM               | Qwen2.5 7B                         | Apache 2.0  |
| Embeddings        | nomic-embed-text                   | Apache 2.0  |
| Banco vetorial    | ChromaDB                           | Apache 2.0  |
| Orquestração      | LangChain                          | MIT         |
| Interface         | Streamlit                          | Apache 2.0  |

---

## 📁 Estrutura

```
assistente-suporte-rag/
├── documentos/            # base de conhecimento fictícia (.md)
│   ├── rh_reembolso.md
│   ├── rh_ferias.md
│   ├── ti_senha.md
│   ├── ti_vpn.md
│   └── geral_beneficios.md
├── config.py              # parâmetros (modelos, chunking, top_k)
├── rag.py                 # lógica central de RAG (compartilhada)
├── ingest.py              # fase offline: cria o banco vetorial
├── app.py                 # fase online: interface Streamlit
├── requirements.txt
└── README.md
```

---

## 🚀 Como rodar

### 1. Instale o Ollama
Baixe em https://ollama.com e depois baixe os modelos:

```bash
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

> Máquina mais fraca? Troque para um modelo menor em `config.py`,
> por exemplo `qwen2.5:3b` ou `llama3.2:3b`.

### 2. Crie o ambiente Python e instale as dependências

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Faça a ingestão (cria o banco vetorial)

```bash
python ingest.py
```

### 4. Suba a interface

```bash
streamlit run app.py
```

Abra o navegador no endereço que o Streamlit mostrar (geralmente
`http://localhost:8501`) e comece a perguntar.

---

## 🧪 Como estudar de verdade com este projeto

O aprendizado vem de **mexer nos parâmetros** (em `config.py`) e observar o
efeito na qualidade das respostas. Rode `python ingest.py` de novo sempre que
mudar algo da ingestão. Sugestões de experimentos:

- **`CHUNK_SIZE`**: compare 200, 500 e 1000. Chunks pequenos são mais precisos
  mas perdem contexto; grandes fazem o contrário.
- **`CHUNK_OVERLAP`**: veja como a sobreposição ajuda a não "cortar" ideias.
- **`TOP_K`**: com quantos trechos a resposta fica melhor sem virar bagunça?
- **`EMBEDDING_MODEL`**: troque por outro modelo de embedding e compare.
- **`LLM_MODEL`**: compare qwen2.5 com mistral ou llama3.2.
- **Prompt**: edite o `PROMPT_TEMPLATE` em `rag.py` e veja como o comportamento
  muda (mais/menos rígido quanto a "não inventar").

### Próximos passos para evoluir
- Suportar PDFs (use `PyPDFLoader` do `langchain-community`).
- Adicionar um **reranker** para reordenar os chunks recuperados.
- Trocar o ChromaDB por **Qdrant** (mais próximo de produção).
- Guardar histórico de conversa (RAG conversacional).
- Avaliar a qualidade com um conjunto de perguntas/respostas de teste.

---

## ⚖️ Sobre licenças

Todos os componentes foram escolhidos por terem licença **permissiva**
(MIT ou Apache 2.0), que permite uso, modificação e redistribuição — inclusive
comercial — sem as restrições de licenças como a *Llama Community License* ou a
*Gemma License*. Ainda assim, **sempre confira a licença no card do modelo**
(Hugging Face / Ollama) antes de usar em outro contexto, pois ela pode variar
entre versões e tamanhos.
